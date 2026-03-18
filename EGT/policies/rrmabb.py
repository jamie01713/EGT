import numpy as np
from numpy import ndarray

from numpy.random import Generator

import gurobipy as gp
from gurobipy import GRB
from.base import BasePolicy, random_subset

from ..envs.mdp import MDP

def cb(N,T,S,A,F): 
    
    return np.sqrt(1/(2*(N+1))*np.log(T*S*A*F*(N+1)))
def restless_flow_grb(
    reward,
    P_hat: ndarray,         # (N, S, A, S)   -- \hat P_n(s'|s,a)
    delta: ndarray,         # (N, S, A)      -- \delta_n(s,a) >= 0
    s1: ndarray,            # (S,)           -- initial state distribution
    *,
    K: float,               # budget per period
    T: int,                 # horizon
    action_cost: ndarray | None = None,  # (A,), default [0,1,2,...]
    log_to_console: bool = False,
    time_limit: float | None = None,
) -> ndarray:
    """
    Solve:
        max  sum_{n,t,s,a,s'} z_n(s,a,s',t) * s
        s.t. budget, flow conservation, initial mass, and transition-band constraints.
    Returns z with shape (N, S, A, S, T).
    """
    # --- shapes & checks ---
    # assert P_hat.ndim == 4 and delta.ndim == 3 and s1.ndim == 1
    N, S, A, S2 = P_hat.shape
    # assert S2 == S, P_hat.shape
    # assert delta.shape == (N, S, A), delta.shape
    # assert s1.shape == (S,), s1.shape
    # assert np.all(delta >= 0.0)
    # assert np.isclose(s1.sum(), 1.0), "s1 must sum to 1"

    if action_cost is None:
        action_cost = np.arange(A, dtype=float)
    action_cost = np.asarray(action_cost, dtype=float)
    assert action_cost.shape == (A,)

    Arms   = tuple(range(N))
    States = tuple(range(S))
    Actions= tuple(range(A))
    Times  = tuple(range(T))
    bad = np.any(np.isnan(P_hat), axis=3) 
    hi = P_hat + delta[:, :, :, None]
    lo = P_hat - delta[:, :, :, None]
    if bad.any():
        hi[bad, :] = 1.0
        lo[bad, :] = 0.0
    hi = np.minimum(1.0, hi)
    lo = np.maximum(0.0, lo)

    # --- model ---
    m = gp.Model("Restless-Flow")
    m.setParam("OutputFlag", 1 if log_to_console else 0)
    if time_limit is not None:
        m.setParam("TimeLimit", float(time_limit))

    # decision: z[n,s,a,sp,t] >= 0
    Z = m.addVars(Arms, States, Actions, States, Times, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="z")

    # objective: hard-code rtilde(s,a) = s  (0-based state index)
    m.setObjective(
        gp.quicksum(Z[n, s, a, sp, t] * reward[0,0,0,s]
                    for n in Arms for s in States for a in Actions for sp in States for t in Times),
        GRB.MAXIMIZE,
    )

    # budget per period: sum z * cost[a] <= K
    m.addConstrs(
        (
            gp.quicksum(Z[n, s, a, sp, t] * float(action_cost[a])
                        for n in Arms for s in States for a in Actions for sp in States)
            <= float(K)
            for t in Times
        ),
        name="budget",
    )

    # flow conservation for t >= 1  (math t = 2..T)
    m.addConstrs(
        (
            gp.quicksum(Z[n, s, a, sp, t] for a in Actions for sp in States)
            ==
            gp.quicksum(Z[n, s_prev, a_prev, s, t-1] for s_prev in States for a_prev in Actions)
            for n in Arms for s in States for t in Times if t >= 1
        ),
        name="flow",
    )

    # initial mass at t = 0  (math t = 1)
    m.addConstrs(
        (
            gp.quicksum(Z[n, s, a, sp, 0] for a in Actions for sp in States) == float(s1[s])
            for n in Arms for s in States
        ),
        name="init",
    )

    # transition band constraints:
    #  z - (P_hat + delta) * denom <= 0
    # -z + (P_hat - delta) * denom <= 0
    for n in Arms:
        for s in States:
            for a in Actions:
                for t in Times:
                    denom = gp.quicksum(Z[n, s, a, y, t] for y in States)
                    for sp in States:
                        m.addConstr(
                            Z[n, s, a, sp, t]
                            - (float(hi[n,s,a,sp])) * denom
                            <= 0.0,
                            name=f"band_hi[n={n},s={s},a={a},sp={sp},t={t}]",
                        )
                        m.addConstr(
                            -Z[n, s, a, sp, t]
                            + (float(lo[n,s,a,sp])) * denom
                            <= 0.0,
                            name=f"band_lo[n={n},s={s},a={a},sp={sp},t={t}]",
                        )

    # solve
    m.optimize()

    # pull solution
    z = np.zeros((N, S, A, S, T), dtype=float)
    if m.Status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        for n in Arms:
            for s in States:
                for a in Actions:
                    for sp in States:
                        for t in Times:
                            z[n, s, a, sp, t] = Z[n, s, a, sp, t].X
    return z

class rrmabb(BasePolicy):
  

    n_actions: int = 2  # binary

    # attributes
    # `n_{sk}` (pseudo-)count of pulls of arm `k` at state `s`
    n_pulls_sk_: ndarray[int]  # (S, N)

    # `q_{sk}` -- estimated immediate reward for pulling arm `k` at state `s` (i.e.
    #  playing `a_k = 1`). This is not quite a q-fun, since it assumes one-off
    #  interaction and no future policy to follow). Also, it has no look-ahead:
    #     \hat{q}_{kas} \approx E_{p_k(x|s, a)} r_{kasx} + \gamma \hat{v}_{kx} \,,
    #  with
    #     \hat{v}_{kx} = q_{k x a_{kx}} \,, a_{kx} \in \arg\max_a q_{kax} \,.
    avg_rew_sk_: ndarray[float]  # (S, N)

    # expected reward for not-pulling an arm `k` (i.e. playing `a_k = 0`) at state `s`
    phi_sk_: ndarray[float]  # (S, N)

    def __repr__(self) -> str:
        return type(self).__name__ 

    def __init__(
        self,
        n_max_steps: int | None,
        budget: int,
        n_states: int,
        /,
        C:float =-1.0,
        C1:float =-1.0,
        *,
        random: Generator = None,
    ) -> None:
        super().__init__(n_max_steps, budget, n_states, random=random)

        # assert isinstance(threshold, float) and -100 <= threshold <= 3
        self.C=C
        self.C1=C1

    def sneak_peek(self, env, /) -> None:
        """Break open the black box and rummage in it for unfair advantage.

        Notes
        -----
        Make sure NOT to reset the GT advantage in `setup_impl` if `sneak-peek`
        is called before the very first update (which automatically does setup).
        """

        # ideally, whatever we get a hold of here should be estimated from some
        #  sample collected burn-in period by standard means
        if not isinstance(env, MDP):
            raise NotImplementedError(type(env))

        # Get the expected reward `\phi_k(a=0, s)` from arm `k` at state `s` if
        #  it is not pulled `a=0`: `\phi_k(a, s) = \sum_x r_k(a, s, x) p_k(x | a, s)`
        # XXX note the __transposed__ output dims: `phi_sk_` is `(S, N,)`!
        # self.phi_sk_ = np.einsum("kasx,kasx->ask", env.kernels, env.rewards)[0]
        self.rewards=env.rewards

    def setup_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        """Initialize the ucb-lcb state from the transition."""
        super().setup_impl(obs, act, rew, new, fin, random=random)

        # init the state-arm tables
        shape = self.n_arms_in_, self.n_actions, self.n_states
        self.n_pulls_sk_ = np.zeros(shape, int)
        self.n_pulls_sk_1 = np.zeros(shape, int)
        self.n_pulls_s_ = np.zeros(shape, int)
        self.avg_rew_sk_ = np.zeros(shape, float)
        self.avg_rew_sk_1=np.zeros(shape,float)
        self.n_kas_ = np.zeros(shape, int)
        self.p_kas1_ = np.zeros(shape, float)
        self.p_kas0_=np.zeros(shape,float)
        self.t=0
        self.t1=0
        self.cal_once=0

        # expected reward of arm `k` leaving state `s` under action `a_k = 0`
        # XXX DO NOT RESET privilieged information!
        if not hasattr(self, "phi_sk_"):
            self.phi_sk_ = np.zeros((self.n_states, self.n_arms_in_), float)

        return self

        # SANITY CHECK (remove when publishing)
        self.run_sum_rew_sk_ = np.zeros(shape, float)

   
    
    def update_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        super().update_impl(obs, act, rew, new, fin, random=random)

        # update of the state-arm pull q-value tables
        # XXX this does `\mu_{n+m} - \mu_n = \frac{m}{n+m} (\bar{x}_m - \mu_n)`
        #     with per-state-arm m, n, and \bar{x}_m
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)
        n_samples, n_arms, *_ = np.shape(obs)
        m_kas = np.zeros_like(self.n_kas_, int)
        np.add.at(m_kas, (idx, act, obs), 1)
        self.n_kas_ += m_kas

        # m_{sk} \bar{x}_{m_{sk}} = \sum_{t: x^k_t = s, a^k_t > 0} r^k_t
        upd_kas = -m_kas * self.p_kas1_
        upd_kas_0=-m_kas*self.p_kas0_
        np.add.at(upd_kas, (idx, act, obs), new == 1)
        np.add.at(upd_kas_0,(idx,act,obs), new==0)

        # update the average per arm-action-state probability estimate
        np.divide(upd_kas, self.n_kas_, where=self.n_kas_ > 0, out=upd_kas)
        np.divide(upd_kas_0, self.n_kas_, where=self.n_kas_ > 0, out=upd_kas_0)
        self.p_kas1_ += upd_kas
        self.p_kas0_+=upd_kas_0
        self.t+=1
        self.t1+=1


        return self

        # SANITY CHECK: test out incremental mean update against a runnning sum
        np.add.at(self.run_sum_rew_sk_, (obs, idx), val_)

        # mean_rew_sk_ is zero if n_pulls_sk_ is zero, otherwise it is the ratio
        #   of run_sum_rew_sk_ to n_pulls_sk_ (see docs pf numpy.divide)
        mean_rew_sk_ = np.zeros_like(self.run_sum_rew_sk_)
        np.divide(
            self.run_sum_rew_sk_,
            self.n_pulls_sk_,
            where=self.n_pulls_sk_ > 0,
            out=mean_rew_sk_,  # <- INPALCE
        )
        assert np.allclose(self.avg_rew_sk_, mean_rew_sk_)

    # uninitialized_decide_impl defaults to `randomsubset(.budget, obs.shape[1])`

    def decide_impl(self, random: Generator, /, obs):
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)
        n_samples, n_arms, *_ = np.shape(obs)
        if self.t<=np.sqrt(self.n_max_steps):
            subsetsr=random_subset(random, n_arms, self.budget, size=1)
        elif self.cal_once==0:
            self.t1=0
            p_optimize=np.stack((self.p_kas0_,self.p_kas1_),axis=-1)
            delta=cb(self.n_kas_,self.n_max_steps,2,2,n_arms)
            z=restless_flow_grb(self.rewards,p_optimize,delta,np.array([1,0]),K=self.budget,T=self.n_max_steps)
            numer = np.sum(z, axis=3)
            denom = np.sum(z, axis=(2, 3))

    # broadcast-safe division with zero-denominator protection
            denom_exp = denom[:, :, None, :]          # (N, S, 1, T)
            self.chi = np.zeros_like(numer)
            np.divide(numer, denom_exp, out=self.chi, where=denom_exp > 0)
            
            s_idx=np.arange(2,dtype=float)[None,:]
            phi=s_idx*self.chi[:,:,1,self.t1]
            
            actions = np.zeros((n_samples,n_arms), dtype=int)

            for b in range(n_samples):
                arms_b   = idx[b]                 # (M,)
                states_b = obs[b]                 # (M,)
                states_b = np.clip(states_b, 0, 1)
                scores   = phi[arms_b, states_b]  # (M,)  == φ_bk

                remaining = int(self.budget)
                for j in np.argsort(-scores):     # decreasing φ
                    if remaining <= 0:
                        break

                    n = int(arms_b[j])
                    s = int(states_b[j])

                    p0 = self.chi[n, s, 0, self.t1]           # (2,)  probs for a∈{0,1}
                   
                   
                    a = random.uniform(size=1,)>p0

                    actions[b, n] = a
                    if a == 1:
                        remaining -= 1
                subsetsr=actions
                self.cal_once=1

        elif self.cal_once==1:
            s_idx=np.arange(2,dtype=float)[None,:]
            phi=s_idx*self.chi[:,:,1,self.t1]
          
            actions = np.zeros((n_samples,n_arms), dtype=int)

            for b in range(n_samples):
                arms_b   = idx[b]                 # (M,)
                states_b = obs[b]       
                states_b=np.clip(states_b,0,1)          # (M,)
                scores   = phi[arms_b, states_b]  # (M,)  == φ_bk

                remaining = int(self.budget)
                for j in np.argsort(-scores):     # decreasing φ
                    if remaining <= 0:
                        break

                    n = int(arms_b[j])
                    s = int(states_b[j])

                    p0 = self.chi[n, s, 0, self.t1]           # (2,)  probs for a∈{0,1}
                   
                   
                    a = random.uniform(size=1,)>p0

                    actions[b, n] = a
                    if a == 1:
                        remaining -= 1
                subsetsr=actions






        return subsetsr
        # return subsetsr

