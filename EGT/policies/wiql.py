import numpy as np
from numpy import ndarray

from numpy.random import Generator

from .base import BasePolicy, random_subset


class WIQL(BasePolicy):
    r"""Whittle index-based Q-learning of [1]_.

    Notes
    -----
    In classical tabular Q-learning, the state-action value function is learnt by,
    essentially, doing an :math:`\alpha`-gradient descent step on the TD(0)-error
    loss (:math:`s, a \to r, x`):

    .. math::

        \hat{Q}(s_t, a_t)
            \lefthookarrow \hat{Q}(s_t, a_t)
            + \alpha \mathbb{E}_{p(r_{t+1}, s_{t+1} |mid s_t, a_t)} \bigl(
                r_{t+1} + \gamma_{s_{t+1}} \hat{V}(s_{t+1}) - \hat{Q}(s_t, a_t)
            \bigr)
        \,,

    where the expectation is estimated by a sample average over the collected
    experience, and :math:`\gamma_x` is zero if the destination state :math:`x`
    is terminal or equals the discount factor :math:`\gamma \in [0, 1)` otherwise.
    The state value function is bootstrapped using the current estimate of
    :math:`\hat{Q}` and defined as :math:`\hat{V}(x) = \max_a \hat{Q}(x, a)`.

    Now, sec 5. of [1]_ reads (emphasis added):
    > We adopt Q-Learning for RMABs and __store Q values separately for each
      arm.__ Q values of state-action pairs are typically used for selecting
      the best action for an arm at each state; however, for RMAB, the problem
      is to select M arms. Our action-selection method ensures that an arm
      whose estimated benefit is higher is more likely to get selected.

    Furthermore, the lines 5-10 of algorithm 1 of sec. 5 in [1]_ describe collection
    of rewards :math:`r_k` (subscript is missing in [1]_) and next states :math:`x_k`
    in a loop over arms :math:`k`. In fact, the Q-learning update makes no sense if
    the collected reward :math:`r` is NOT per-arm.

    Therefore, WIQL maintains an independent Q-function approximation for each arm
    and learns them based on their individual :math:`(s_t, a_t, r_{t+1}, s_{t+1})`
    transitions.

    References
    ----------
    .. [1] Biswas, A., Aggarwal, G., Varakantham, P., & Tambe, M. (2021). "Learn
       to intervene: An adaptive learning policy for restless bandits in application
       to preventive healthcare" In Proceedings of the Thirtieth International Joint
       Conference on Artificial Intelligence, IJCAI-21. Pages 4039-4046.
       https://doi.org/10.24963/ijcai.2021/556
    """

    n_actions: int = 2  # binary
    alpha: float | None
    gamma: float
    zero_init: bool

    # attributes
    # \hat{q}_{aks}
    #     \approx E_{p_k(x|s, a)} r_{kasx} + \gamma \max_a q_{akx}
    qval_aks_: ndarray[float]  # (A, N, S)
    n_aks_: ndarray[int]  # (A, N, S)

    def __repr__(self) -> str:
        """See .whittle.Whittle.__repr__ for an insightful note."""

        parstr = f"($\\alpha$={self.alpha}, $\\beta$={self.gamma})"
        return type(self).__name__ + parstr

    def __init__(
        self,
        n_max_steps: int | None,
        budget: int,
        n_states: int,
        /,
        gamma: float,
        alpha: float | None = 0.5,
        zero_init: bool = True,
        *,
        random: Generator = None,
    ) -> None:
        super().__init__(n_max_steps, budget, n_states, random=random)

        # the lerarning rate (None for the schedule from the paper)
        assert alpha is None or 0 <= alpha <= 1
        self.alpha = alpha

        # we allow unit \gamma contrary to the common inf-horizon discounted
        #  q-learning setup.
        assert isinstance(gamma, float) and 0 <= gamma <= 1
        self.gamma = gamma

        # the zero-init as indicated in algorithm 1 of [1]_
        self.zero_init = zero_init

    def setup_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        """Initialize the ucb-lcb state from the transition."""
        super().setup_impl(obs, act, rew, new, fin, random=random)

        # init the arm-state-action value table
        shape = self.n_actions, self.n_arms_in_, self.n_states
        self.qval_aks_ = np.zeros(shape, float)  # random.normal(size=shape)
        self.n_aks_ = np.zeros(shape, int)

        return self

    def update_impl(self, /, obs, act, rew, new, fin, *, random: Generator = None):
        """Update the q-function estimate on the batch of transitions."""

        # let the base class update the its state
        super().update_impl(obs, act, rew, new, fin, random=random)

        # update of the arm-state-action q-value tables
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)

        # `m_{aks}` the number of sample which had action `a` applied to arm `k`
        #  in state `s`
        # XXX the `obs-act-rew-new` arrays have shape `(batch, N)` and `batch` is
        #  not necessarily one. `fin` has shape `(batch,)` and take values ±1, or 0.
        # XXX strictly speaking in RL terms, our env has vector state space (vector
        #  `s \in S^N` indicating state `s_k` of arm `k`) and vector action space
        #  where `a \in [A]^N` is a vector of control signals applied to each arm:
        #  `a_k` tells us what was issued to the `k`-th arm.
        m_aks = np.zeros_like(self.n_aks_, int)
        np.add.at(m_aks, (act, idx, obs), 1)
        self.n_aks_ += m_aks

        # if the transition terminated the episode, then we MUST use zero as the
        #  the value estimate at the next state `x_j`, rather the `\max_u q(x_j, u)`.
        #  Because the value at the terminal state, at which we can state ad infinitum,
        #  is assumed to be ZERO.
        gam = np.where(fin[..., np.newaxis] > 0, 0.0, self.gamma)

        # compute the temporal-difference target for the observed SARX data and each arm
        #  `\delta^0_{jk} = r_{jk} + \gamma 1_{f_j \neq \top} \max_u q_k(x_{jk}, u)`
        #  for transition `s_j, a_j \to r_j, x_j` from the batch (origin state `s_j`
        #  consequence state `x_j`).
        td_jk = rew + gam * np.max(self.qval_aks_, axis=0)[idx, new]

        # get the gradient of the td-error ell-2 loss:
        #   \frac1J \sum_{jk} \frac12 (\delta^0_{jk} - q_k(s_{jk}, a_{jk}))^2
        #  the gradient wrt `q_k` as a function is
        #   g: (s, a)
        #       \mapsto \frac1J \sum_{j \colon s_{jk} = s, a_{jk} = a}
        #           (q_k(s_{jk}, a_{jk}) - \delta^0_{jk})
        grad_aks = np.zeros_like(self.qval_aks_)
        qval_jk = self.qval_aks_[act, idx, obs]
        np.add.at(grad_aks, (act, idx, obs), qval_jk - td_jk)
        np.divide(grad_aks, m_aks, where=m_aks > 0, out=grad_aks)
        # XXX `grad_aks` is -ve td-error of arm `k` with action `a` in state `s`.
        #  if `(s, a)` were not observed for arm `k` then it is zero

        # make a step in direction of reducing the td(0) error
        # XXX Biswas et al. (2021) mention this schedule in the end of sec 5.
        alpha = 1 / (self.n_aks_ + 1) if self.alpha is None else self.alpha  # (A, N, S)
        self.qval_aks_ -= alpha * grad_aks

        return self

    # uninitialized_decide_impl defaults to `randomsubset(.budget, obs.shape[1])`

    def decide_impl(self, random: Generator, /, obs):
        """Decide the action to play to each arm at the provided observed state."""

        # `obs` is (batch, n_arms) and, if initialized, `n_arms == .n_arms_in_`
        # XXX usually `batch == 1`, i.e. single-element batch of observations.
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)

        # get the number of arms in multi-arm 2d+ data
        n_samples, n_arms, *_ = np.shape(obs)  # XXX `...` below is `n_samples`

        # the estimated subsidy for not playing `a=1` for arm `k` in state `s`
        q_ak = self.qval_aks_[:, idx, obs]  # (A, ..., N)
        q_0k, q_1k = q_ak[0], q_ak[1]

        # if an arm `k` has never been acted upon by `a` in state `s`, then the
        #  q-value estimate `q_k(s, a)` is undefined.
        if self.zero_init:
            m_ak = self.n_aks_[:, idx, obs]  # (A, ..., N)
            q_0k = np.where(m_ak[0] > 0, q_0k, -np.inf)
            q_1k = np.where(m_ak[1] > 0, q_1k, np.inf)

        # prepare action vector using on the estimated advantages of playing `a_k = 1`
        #  for arm `k` in its current state `s_k`: the higher the advantage, then
        #  more reason to pull. Whittle index's subsidy `\lambda_k` is, roughly,
        #     q_k(s_k, a=1) - \lambda_k \approx q_k(s, a=0) \,.
        subset_lam = np.zeros((n_samples, n_arms), int)
        #top_k = np.argsort(q_1k - q_0k, -1)[..., -self.budget :]#   # (..., N)


# Example setup:
# q_1k = np.array([
#     [5.0, 1.0, 3.0, 7.0],
#     [2.0, 8.0, 6.0, 4.0]
# ])
# q_0k = np.zeros_like(q_1k)  # for illustration
# self.budget = 2

        diff = q_1k - q_0k          # Shape (m, n)
        m, n = diff.shape

        # 1) Create (m, budget) array filled with -1
        top_k = np.full((m, self.budget), -1, dtype=int)

        # 2) Fill each row of 'top_k'
        for i in range(m):
            row_diff = diff[i]
            
            # Valid columns where diff > 0
            valid_indices = np.where(row_diff >=0)[0]
            if valid_indices.size == 0:
                # No valid columns => leave row as all -1
                continue
            
            # Sort valid columns by ascending diff
            sorted_idx = np.argsort(row_diff[valid_indices])  # ascending order
            sorted_valid_indices = valid_indices[sorted_idx]
            
            # Keep the 'largest' entries => last budget in ascending sort
            if sorted_valid_indices.size <= self.budget:
                top_k[i, :sorted_valid_indices.size] = sorted_valid_indices
            else:
                top_k[i, :] = sorted_valid_indices[-self.budget:]

        # 3) Remove columns that at least one row did not fill
        #    i.e., count how many columns each row has != -1, then take the min
        cols_used_per_row = np.array([(row != -1).sum() for row in top_k])
        if cols_used_per_row.size == 0:
            # Edge case: if m=0 or something unexpected, shape = (m, 0)
            final_cols = 0
        else:
            # The minimum columns actually used among rows
            final_cols = cols_used_per_row.min()

        # Slice 'top_k' down to keep only the columns used by all rows
        top_k = top_k[:, :final_cols]

# 'top_k' now has shape (m, final_cols) where final_cols <= self.budget



        np.put_along_axis(subset_lam, top_k, 1, axis=-1)

        # draw a random subset for each sample and then pick which action to play
        #  with probability `self.epsilon` (for \epsilon-greedy)
        subset_rnd = random_subset(random, n_arms, self.budget, size=n_samples)

        # in [Biswas et al.; 2021) the number of interactions equals the number of
        #  q-value updates since they use batch size = 1. here it is `self.n_samples_`
        epsilon = n_arms / (n_arms + self.n_samples_)
        is_random = random.uniform(size=(n_samples, 1)) < epsilon

        return np.where(is_random, subset_rnd, subset_lam)
