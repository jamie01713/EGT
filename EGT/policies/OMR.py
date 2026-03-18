import numpy as np
from numpy import ndarray

from numpy.random import Generator

import gurobipy as gp
from gurobipy import GRB
from.base import BasePolicy, random_subset

from ..envs.mdp import MDP


def mu_problem_grb(
    reward,
    P: ndarray,            # (N, S, A, S)  transition P_n(s,a -> s')
    s1: ndarray,           # (S,)          initial state distribution
    *, 
    K: float,              # budget per period
    T: int,                # horizon
    # r_state: ndarray | None = None,  # (S,) or (N,S); reward depends only on state
    action_cost: ndarray | None = None,  # (A,) cost for action 'a' in budget
    log_to_console: bool = False,
    time_limit: float | None = None,
) -> np.ndarray:
    """
    Solve:
        max   Σ_{n=1}^N Σ_{t=1}^T Σ_{s,a} μ_n(s,a;t) * r_state(s)
        s.t.  Σ_{n,s,a} a_cost[a] μ_n(s,a;t) ≤ K,                 ∀t
              Σ_a μ_n(s,a;t) = Σ_{s',a'} μ_n(s',a';t-1) P_n(s',a',s),  ∀n,s,t≥2
              Σ_a μ_n(s,a;1) = s1(s),                               ∀n,s
              μ ≥ 0

    Returns μ as an array of shape (N, S, A, T).
    """
    # ---- shapes & defaults ----
    assert P.ndim == 4
    N, S, A, S2 = P.shape
    assert S2 == S, P.shape
    s1 = np.asarray(s1, dtype=float)
    assert s1.shape == (S,)
    assert np.isclose(s1.sum(), 1.0), "s1 must sum to 1."

  

    if action_cost is None:
        action_cost = np.arange(A, dtype=float)
    action_cost = np.asarray(action_cost, dtype=float)
    assert action_cost.shape == (A,)

    Arms, States, Actions, Times = tuple(range(N)), tuple(range(S)), tuple(range(A)), tuple(range(T))

    # ---- model ----
    m = gp.Model("Occupancy-LP")
    m.setParam("OutputFlag", 1 if log_to_console else 0)
    if time_limit is not None:
        m.setParam("TimeLimit", float(time_limit))

    # decision vars: μ[n,s,a,t] ≥ 0
    MU = m.addVars(Arms, States, Actions, Times, lb=0.0, vtype=GRB.CONTINUOUS, name="mu")

    # objective: max Σ μ * r(s)
    m.setObjective(
        gp.quicksum(MU[n, s, a, t] * reward[0,0,0,s]
                    for n in Arms for s in States for a in Actions for t in Times),
        GRB.MAXIMIZE,
    )

    # (4) Budget per t: Σ_{n,s,a} cost[a] * μ ≤ K
    m.addConstrs(
        (
            gp.quicksum(MU[n, s, a, t] * float(action_cost[a])
                        for n in Arms for s in States for a in Actions) <= float(K)
            for t in Times
        ),
        name="budget",
    )

    # (5) Flow conservation for each n,s and t≥1 (math t=2..T)
    #     Σ_a μ_n(s,a,t) = Σ_{s',a'} μ_n(s',a',t-1) P_n(s',a',s)
    for n in Arms:
        for s in States:
            for t in range(1, T):
                lhs = gp.quicksum(MU[n, s, a, t] for a in Actions)
                rhs = gp.quicksum(MU[n, sp, ap, t-1] * float(P[n, sp, ap, s])
                                  for sp in States for ap in Actions)
                m.addConstr(lhs == rhs, name=f"flow[n={n},s={s},t={t}]")

    # (6) Initial: Σ_a μ_n(s,a,0) = s1[s]
    m.addConstrs(
        (gp.quicksum(MU[n, s, a, 0] for a in Actions) == float(s1[s])
         for n in Arms for s in States),
        name="init",
    )

    # solve
    m.optimize()

    # extract μ
    mu = np.zeros((N, S, A, T), dtype=float)
    if m.Status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        for n in Arms:
            for s in States:
                for a in Actions:
                    for t in Times:
                        mu[n, s, a, t] = MU[n, s, a, t].X
    return mu






class OMR(BasePolicy):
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
        self.p_sk_ = env.kernels
        self.rewards=env.rewards
        return self

    def setup_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        """Initialize the ucb-lcb state from the transition."""
        super().setup_impl(obs, act, rew, new, fin, random=random)

        # init the state-arm tables
      
        self.t=0
        self.cal_once=0
 
 

        # expected reward of arm `k` leaving state `s` under action `a_k = 0`
        # XXX DO NOT RESET privilieged information!
    
        return self
    def update_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        super().update_impl(obs, act, rew, new, fin, random=random)

       
        self.t+=1
        return self
    def decide_impl(self, random: Generator, /, obs):
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)
        n_samples, n_arms, *_ = np.shape(obs)
        if self.cal_once==0:
            mu=mu_problem_grb(self.rewards,self.p_sk_,np.array([1,0]),K=self.budget,T=self.n_max_steps)
            self.cal_once=1
            denom = mu.sum(axis=2, keepdims=True)          # (N,S,1,T)
            self.chi = np.zeros_like(mu, dtype=float)
            np.divide(mu, denom, out=self.chi, where=denom > 0)
        s_idx=np.arange(2,dtype=float)[None,:]
        phi=s_idx*self.chi[:,:,1,self.t]
        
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

                p0 = self.chi[n, s, 0, self.t]           # (2,)  probs for a∈{0,1}
            
            
                a = random.uniform(size=1,)>p0

                actions[b, n] = a
                if a == 1:
                    remaining -= 1
            subsetsr=actions
        return subsetsr
    
