import numpy as np
from numpy import ndarray

from numpy.random import Generator

from .base import BasePolicy
from ..envs.mdp import MDP

class Greedy_Original(BasePolicy):
    n_actions: int = 2
    incremental: ndarray[float]
    def __repr__(self) -> str:
      return type(self).__name__
    
    def __init__(
        self,
        n_max_steps: int | None,
        budget: int,
        n_states: int,
        random: Generator = None,
    ) -> None:
        super().__init__(n_max_steps, budget, n_states, random=random)
    def sneak_peek(self, env, /) -> None:
       if not isinstance(env, MDP):
            raise NotImplementedError(type(env))
       #rewardno=np.einsum("kasx,kasx->kas", env.kernels, env.rewards)[0]
       self.incremental=np.einsum("kasx,kasx->ask", env.kernels, env.rewards)[1]-np.einsum("kasx,kasx->ask", env.kernels, env.rewards)[0]
    def decide_impl(self, random: Generator, /, obs):
        idx = np.broadcast_to(np.arange(self.n_arms_in_)[np.newaxis], obs.shape)
        incre=self.incremental[obs,idx]
        m, n = incre.shape

# 1) Create an (m, budget) array filled with -1
        order = np.full((m, self.budget), -1, dtype=int)

    # 2) Fill each row of 'order'
        for i in range(m):
            row_lam = incre[i]
            row_rand = np.random.random(n)  # Tie-breaking random draws

            # Valid indices = where lam_bk[i] > 0
            valid_indices = np.where(row_lam > 0)[0]
            if valid_indices.size == 0:
                # No valid columns; leave this row as all -1
                continue

            # Sort valid indices: primary key lam_bk ascending, secondary key row_rand ascending
            sorted_idx = np.lexsort((row_rand[valid_indices], row_lam[valid_indices]))
            sorted_valid_indices = valid_indices[sorted_idx]

            # If there are fewer than or equal to 'budget' valid indices, use them all; else keep only top 'budget'
            if sorted_valid_indices.size <= self.budget:
                order[i, :sorted_valid_indices.size] = sorted_valid_indices
            else:
                order[i, :] = sorted_valid_indices[-self.budget:]

    # 3) Remove any columns that at least one row could not fill
    #    Count how many entries in each row are != -1
        cols_used_per_row = np.array([(row != -1).sum() for row in order])
        if cols_used_per_row.size == 0:
            # Edge case: if m=0 or something unexpected, shape becomes (m, 0)
            final_cols = 0
        else:
            # The minimum count of used columns across all rows
            final_cols = cols_used_per_row.min()

        # Slice 'order' to keep only those columns
        order = order[:, :final_cols]
        # get the binary interaction mask (integers)
        # XXX we don't care if we are under budget
        subsets = np.zeros(incre.shape, int)
        np.put_along_axis(subsets, order, 1, axis=-1)
    #    order = np.lexsort((incre, np.clip(incre, min=-10000)), axis=-1)
    #    subsets = np.zeros(order.shape, int)
    #    np.put_along_axis(subsets, order[..., -self.budget :], 1, axis=-1)

        return subsets
    
     