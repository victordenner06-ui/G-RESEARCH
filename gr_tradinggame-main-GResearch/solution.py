import numpy as np

# Round 3, "tournament" approach: no model of the other teams. We run many virtual players in
# parallel, each with a simple rule "accept any reward in [lo, hi] when free", and replay them
# against the real field of this game: a virtual player wins a round if it would have accepted
# and no other real team accepted. For real, we play the rule of the current best virtual player.
# How many other teams accepted on each round comes from totals only (the order of other_scores
# may change): new locks now = accepts, plus the teams whose lockout just ended.

LOS = [0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30]
HIS = [10, 15, 20, 30, float("inf")]
DEFAULT = (10, float("inf"))  # rule used before the tournament has enough data
MIN_ROUNDS = 40               # settled rounds before trusting the tournament

RULES = [(lo, hi) for lo in LOS for hi in HIS if hi > lo]
_lo = np.array([r[0] for r in RULES])
_hi = np.array([r[1] for r in RULES])


class Solution:
	def __init__(self):
		self.reset()

	def reset(self):
		self.last_t = 0
		self.n = None
		self.rewards = {}
		self.locked = {}
		self.sums = {}
		self.won = {}
		self.acc = {1: {}, 2: {}}  # lag hypothesis -> round j -> other teams that accepted on j
		self.bad = [0, 0]
		self.settled = 0
		self.vscore = np.zeros(len(RULES))
		self.vfree_at = np.zeros(len(RULES), int)  # round from which each virtual player is free

	def lag(self):
		return 1 if self.bad[0] < self.bad[1] else 2

	def observe(self, t, other_scores, lockout):
		n = len(other_scores)
		if n != self.n:
			self.n = n
			self.locked = {t - 1: 0}
			self.sums = {}
			self.acc = {1: {}, 2: {}}
			self.settled = t - 1
		self.locked[t] = sum(1 for _, f in other_scores if f)
		self.sums[t] = sum(float(s) for s, _ in other_scores)
		if t - 1 in self.sums:
			self.won[t - 1] = self.sums[t] - self.sums[t - 1] > 1e-9
		if t - 1 not in self.locked:
			return
		for lag in (1, 2):
			j = t - lag
			if j < 1:
				continue
			acc = self.acc[lag]
			a = self.locked[t] - self.locked[t - 1] + acc.get(j - lockout, 0)
			if a < 0:
				self.bad[lag - 1] += 1
				a = 0
			if self.won.get(j) and a == 0:
				self.bad[lag - 1] += 1
				a = 1
			acc[j] = a
		# replay the virtual players on every round whose outcome is now known
		acc = self.acc[self.lag()]
		while self.settled + 1 in acc and self.settled + 1 in self.rewards:
			j = self.settled + 1
			x = self.rewards[j]
			take = (self.vfree_at <= j) & (_lo <= x) & (x <= _hi)
			if acc[j] == 0:
				self.vscore[take] += x
			self.vfree_at[take] = j + lockout + 1
			self.settled = j

	def play(self, reward: float, lockout: int, t: int, T: int, your_score: float, other_scores: list[tuple[float, bool]], is_locked: bool) -> bool:
		"""
		Return True to accept the reward, False to skip.

		Called every round (including while locked out, so you can track history).
		If you are locked out (is_locked == True), returning True has no effect.

		Parameters:
		    reward       - the reward offered this round (float)
		    lockout      - rounds you will be locked out if you accept (int)
		    t            - current round number, starting at 1 (int)
		    T            - total number of rounds (int)
		    your_score   - your cumulative score so far at round t-1 (float)
		    other_scores - list of (score, is_locked) for other teams at round t-1 (list of tuples: [(float, bool), ...]). Empty [] on round 1.
		    is_locked    - bool, whether you are currently locked out this round

		Returns:
		    bool - True to accept, False to skip
		"""
		if t <= self.last_t or t > self.last_t + 1:  # new game (or rounds missed)
			self.reset()
		self.last_t = t
		reward = float(reward)
		lockout = max(int(lockout), 0)
		self.rewards[t] = reward
		if other_scores:
			self.observe(t, other_scores, lockout)
		if is_locked:
			return False
		if T - t < lockout:  # last rounds: a lockout costs nothing any more
			return reward > 0
		if not self.n:  # playing alone
			return reward >= 20
		lo, hi = DEFAULT if self.settled < MIN_ROUNDS else RULES[int(np.argmax(self.vscore))]
		return bool(lo <= reward <= hi)


play = Solution().play
