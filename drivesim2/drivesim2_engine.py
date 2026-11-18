"""
DriveSim 2 — persisted standalone game simulator.

Extracted from the successfully executed Step 2 engine cell.
The smoke-test execution section is excluded.
"""

from __future__ import annotations
import os, sys, json, math, time, random, traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
PLAY_MODEL_PATH = None
RULES = {'quarters': 4, 'quarter_seconds': 900, 'regulation_seconds': 3600, 'halftime_seconds': 1800, 'two_minute_warning_seconds': 120, 'play_clock_seconds': 40, 'play_clock_after_stoppage': 25, 'timeouts_per_half': 3, 'ot_timeouts_per_team': 3, 'timeouts_reset_at_halftime': True, 'field_length_yards': 100, 'end_zone_yards': 10, 'touchback_start_yardline': 25, 'punt_touchback_yardline': 20, 'td_points': 6, 'fg_points': 3, 'pat_points': 1, 'two_point_points': 2, 'safety_points': 2, 'pat_distance_yards': 33, 'two_point_start_yardline': 2, 'fourth_down_go_threshold_yardline': 55, 'fourth_down_short_distance': 2, 'fg_base_success': {20: 0.985, 30: 0.965, 40: 0.9, 50: 0.78, 55: 0.69, 60: 0.52, 65: 0.25}, 'blocked_punt_rate': 0.007, 'blocked_fg_rate': 0.008, 'fumble_on_rush_rate': 0.012, 'fumble_on_reception_rate': 0.01, 'fumble_on_sack_rate': 0.025, 'penalty_rate': 0.06, 'offensive_penalty_share': 0.52, 'defensive_penalty_share': 0.48, 'accepted_penalty_rate': 0.78, 'penalty_yard_choices': [5, 10, 15], 'normal_play_seconds': (24, 38), 'hurry_play_seconds': (10, 23), 'slow_play_seconds': (32, 40), 'min_usage_weight': 0.001, 'qb_scramble_rate': 0.055, 'target_tight_end_bonus': 1.0, 'target_wr_bonus': 1.1, 'target_rb_bonus': 0.8, 'two_point_base_rate_after_td': 0.025, 'onside_base_rate': 0.01, 'onside_recovery_rate': 0.105, 'challenges_enabled': False, 'challenge_note': 'Skipped in v1; no replay overturn model.', 'regular_season_ot_enabled': True, 'max_ot_seconds': 600}
play_model = None
players_df = pd.DataFrame()
OUTCOME_GROUPS = {}
GLOBAL_OUTCOME_GROUPS = {}
CAL = {}


def configure_engine(players=None, action_model=None, outcome_groups=None, global_outcome_groups=None, calibration=None):
    """Inject runtime assets without importing notebook state or hard-coded local paths."""
    global players_df, play_model, OUTCOME_GROUPS, GLOBAL_OUTCOME_GROUPS, CAL
    players_df = players.copy() if players is not None else pd.DataFrame()
    play_model = action_model
    OUTCOME_GROUPS = outcome_groups or {}
    GLOBAL_OUTCOME_GROUPS = global_outcome_groups or {}
    CAL = calibration or {}
    return True

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default

def bucket_distance(d):
    d = safe_float(d, 10)
    if d <= 2:
        return 'short'
    if d <= 5:
        return 'medium'
    if d <= 10:
        return 'long'
    return 'very_long'

def bucket_field(y):
    y = safe_float(y, 50)
    if y <= 10:
        return 'goal'
    if y <= 20:
        return 'red_zone'
    if y <= 40:
        return 'plus'
    if y <= 60:
        return 'midfield'
    return 'backed_up'

def bucket_down(d):
    if d in (1, 2, 3, 4):
        return str(int(d))
    return 'none'

def clock_hurry_factor(state):
    if state.game_seconds_remaining <= 120:
        return 1.3
    if state.game_seconds_remaining <= 300:
        return 1.15
    return 1.0

def score_hurry_factor(state):
    diff = state.offense_score - state.defense_score
    if diff <= -14:
        return 1.35
    if diff <= -7:
        return 1.2
    if diff >= 14:
        return 0.75
    if diff >= 7:
        return 0.88
    return 1.0

def is_two_minute_warning(state):
    return state.half in (1, 2) and state.half_seconds_remaining <= 120 and (not state.two_minute_warning_used)
def build_roster(team, season=2025):
    # Standalone mode must work before research assets are injected.
    required = {'team', 'season', 'player_id', 'player_name', 'position_clean'}
    if players_df.empty or not required.issubset(players_df.columns):
        return []
    d = players_df[(players_df['team'] == team) & (players_df['season'] <= season)].copy()
    if d.empty:
        return []
    sort_cols = [c for c in ['season', 'week'] if c in d.columns]
    d = d.sort_values(sort_cols).tail(100)
    agg = d.groupby(['player_id', 'player_name', 'position_clean'], dropna=False).agg(carries=('carries', 'sum'), targets=('targets', 'sum'), receptions=('receptions', 'sum'), rushing_yards=('rushing_yards', 'sum'), receiving_yards=('receiving_yards', 'sum'), passing_yards=('passing_yards', 'sum'), passing_tds=('passing_tds', 'sum'), rushing_tds=('rushing_tds', 'sum'), receiving_tds=('receiving_tds', 'sum'), target_share=('target_share', 'mean'), offense_snaps=('offense_snaps', 'sum'), offense_pct=('offense_pct', 'mean')).reset_index()
    agg['position_clean'] = agg['position_clean'].astype(str).str.upper()
    rb_q = agg['position_clean'].isin(['RB', 'FB', 'HB'])
    wr_q = agg['position_clean'].isin(['WR'])
    te_q = agg['position_clean'].isin(['TE'])
    qb_q = agg['position_clean'].isin(['QB'])
    total_carries = agg.loc[~qb_q, 'carries'].sum()
    if total_carries > 0:
        agg['carry_share_derived'] = agg['carries'].clip(lower=0) / total_carries
    else:
        agg['carry_share_derived'] = 0.0
    total_targets = agg.loc[~qb_q, 'targets'].sum()
    if total_targets > 0:
        agg['target_share_derived'] = agg['targets'].clip(lower=0) / total_targets
    else:
        agg['target_share_derived'] = 0.0
    agg.loc[wr_q, 'target_weight'] = agg.loc[wr_q, 'target_share_derived'] * RULES['target_wr_bonus']
    agg.loc[te_q, 'target_weight'] = agg.loc[te_q, 'target_share_derived'] * RULES['target_tight_end_bonus']
    agg.loc[rb_q, 'target_weight'] = agg.loc[rb_q, 'target_share_derived'] * RULES['target_rb_bonus']
    agg['target_weight'] = agg['target_weight'].fillna(0)
    agg['target_weight'] = agg['target_weight'].clip(lower=RULES['min_usage_weight'])
    if agg.loc[~qb_q, 'target_weight'].sum() <= 0:
        agg.loc[wr_q, 'target_weight'] = 1.1
        agg.loc[te_q, 'target_weight'] = 1.0
        agg.loc[rb_q, 'target_weight'] = 0.8
    qb = agg[qb_q].sort_values(['offense_pct', 'passing_yards'], ascending=False)
    qbid = qb.iloc[0]['player_id'] if not qb.empty else None
    return {'team': team, 'players': agg, 'qb_id': qbid}

@dataclass
class GameState:
    home_team: str
    away_team: str
    quarter: int = 1
    half: int = 1
    game_seconds_remaining: int = 3600
    half_seconds_remaining: int = 1800
    quarter_seconds_remaining: int = 900
    possession: str = ''
    defense: str = ''
    down: int = 1
    distance: int = 10
    yardline_100: int = 75
    home_score: int = 0
    away_score: int = 0
    home_timeouts: int = 3
    away_timeouts: int = 3
    first_half_kickoff_team: str = ''
    second_half_kickoff_team: str = ''
    two_minute_warning_used: bool = False
    drive_number: int = 0
    play_number: int = 0
    game_over: bool = False
    overtime: bool = False
    drive_start_seconds: int = 3600
    drive_start_yardline: int = 75
    last_play_clock: int = 40
    drive_log: list = field(default_factory=list)
    play_log: list = field(default_factory=list)

    def validate(self):
        assert self.home_team
        assert self.away_team
        assert self.possession in (self.home_team, self.away_team)
        assert self.defense in (self.home_team, self.away_team)
        assert self.possession != self.defense
        assert 1 <= self.quarter <= 5
        assert self.half in (1, 2, 3)
        assert 0 <= self.game_seconds_remaining <= 3600
        assert 0 <= self.half_seconds_remaining <= 1800
        assert 0 <= self.quarter_seconds_remaining <= 900
        assert self.down in (1, 2, 3, 4)
        assert 1 <= self.distance <= 100
        assert 0 <= self.yardline_100 <= 100
        assert 0 <= self.home_timeouts <= 3
        assert 0 <= self.away_timeouts <= 3
        assert self.home_score >= 0
        assert self.away_score >= 0
        return True

    @property
    def offense_score(self):
        return self.home_score if self.possession == self.home_team else self.away_score

    @property
    def defense_score(self):
        return self.away_score if self.possession == self.home_team else self.home_score

    def set_score(self, team, points):
        if team == self.home_team:
            self.home_score += int(points)
        elif team == self.away_team:
            self.away_score += int(points)
        else:
            raise ValueError(team)

class DriveSim2:

    def __init__(self, home_team, away_team, seed=1, home_rating=0.0, away_rating=0.0, home_pace=1.0, away_pace=1.0, home_pass_rate=None, away_pass_rate=None, spread=None, total=None):
        self.home_team = home_team
        self.away_team = away_team
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.py_rng = random.Random(self.seed)
        self.ratings = {home_team: float(home_rating), away_team: float(away_rating)}
        self.pace = {home_team: float(home_pace), away_team: float(away_pace)}
        self.pass_rate_override = {home_team: home_pass_rate, away_team: away_pass_rate}
        self.spread = spread
        self.total = total
        self.rosters = {home_team: build_roster(home_team), away_team: build_roster(away_team)}
        self.player_stats = defaultdict(lambda: defaultdict(float))
        self.state = GameState(home_team=home_team, away_team=away_team, possession=away_team, defense=home_team, first_half_kickoff_team=away_team, second_half_kickoff_team=home_team)
        self.state.validate()

    def get_score(self, team):
        return self.state.home_score if team == self.home_team else self.state.away_score

    def timeouts(self, team):
        return self.state.home_timeouts if team == self.home_team else self.state.away_timeouts

    def use_timeout(self, team):
        if team == self.home_team:
            if self.state.home_timeouts > 0:
                self.state.home_timeouts -= 1
                return True
        elif self.state.away_timeouts > 0:
            self.state.away_timeouts -= 1
            return True
        return False

    def swap_possession(self):
        old = self.state.possession
        self.state.possession = self.state.defense
        self.state.defense = old

    def score(self, team, points):
        self.state.set_score(team, points)

    def roster(self, team):
        r = self.rosters.get(team)
        if isinstance(r, dict):
            return r['players']
        return pd.DataFrame()

    def choose_qb(self, team):
        r = self.rosters.get(team)
        if not r or r['qb_id'] is None:
            return None
        d = r['players']
        x = d[d['player_id'] == r['qb_id']]
        if x.empty:
            return None
        return x.iloc[0]

    def choose_rusher(self, team):
        d = self.roster(team)
        if d.empty:
            return None
        candidates = d[d['position_clean'].isin(['RB', 'FB', 'HB', 'QB'])].copy()
        if candidates.empty:
            candidates = d.copy()
        w = candidates['carry_share_derived'].fillna(0).to_numpy()
        if w.sum() <= 0:
            w = np.ones(len(candidates))
        w = w / w.sum()
        idx = self.rng.choice(len(candidates), p=w)
        return candidates.iloc[idx]

    def choose_receiver(self, team):
        d = self.roster(team)
        if d.empty:
            return None
        candidates = d[d['position_clean'].isin(['WR', 'TE', 'RB', 'FB'])].copy()
        if candidates.empty:
            candidates = d.copy()
        w = candidates['target_weight'].fillna(0).to_numpy()
        if w.sum() <= 0:
            w = np.ones(len(candidates))
        w = w / w.sum()
        idx = self.rng.choice(len(candidates), p=w)
        return candidates.iloc[idx]

    def record_player(self, player, field_name, value=1):
        if player is None:
            return
        pid = player.get('player_id', None)
        name = player.get('player_name', 'UNKNOWN')
        key = str(pid) if pd.notna(pid) else str(name)
        self.player_stats[key]['player_id'] = pid
        self.player_stats[key]['player_name'] = name
        self.player_stats[key][field_name] += float(value)

    def model_action(self):
        s = self.state
        X = pd.DataFrame([{'down': s.down, 'ydstogo': s.distance, 'yardline_100': s.yardline_100, 'qtr': s.quarter, 'game_seconds_remaining': s.game_seconds_remaining, 'half_seconds_remaining': s.half_seconds_remaining, 'score_differential': s.offense_score - s.defense_score, 'posteam_timeouts_remaining': self.timeouts(s.possession), 'defteam_timeouts_remaining': self.timeouts(s.defense), 'down_missing': 0}])
        if play_model is None:
            p = {'run': 0.50, 'pass': 0.50, 'punt': 0.0, 'field_goal': 0.0}
        else:
            probs = play_model.predict_proba(X)[0]
            classes = list(play_model.classes_)
            p = dict(zip(classes, probs))
        if s.down == 4:
            return self.fourth_down_decision(p)
        if s.yardline_100 <= 40 and s.down >= 3:
            if p.get('field_goal', 0) >= 0.25:
                return 'field_goal'
        actions = ['run', 'pass']
        weights = np.array([max(p.get('run', 0.0), 0.001), max(p.get('pass', 0.0), 0.001)])
        hurry = clock_hurry_factor(s) * score_hurry_factor(s)
        if hurry > 1.15:
            weights[1] *= hurry
        if s.yardline_100 <= 10:
            weights[0] *= 1.15
        if s.down == 3 and s.distance >= 8:
            weights[1] *= 1.2
        weights = weights / weights.sum()
        return self.rng.choice(actions, p=weights)

    def fourth_down_decision(self, model_probs):
        s = self.state
        if s.yardline_100 >= 60 and s.distance > 3:
            return 'punt'
        if s.yardline_100 <= 45:
            kick_prob = model_probs.get('field_goal', 0.0)
            if s.distance > 4 and kick_prob >= 0.2:
                return 'field_goal'
        if s.yardline_100 <= 10 and s.distance <= 3:
            return 'go'
        trailing = s.offense_score < s.defense_score
        late = s.game_seconds_remaining <= 600
        go_score = 0.0
        if s.distance <= RULES['fourth_down_short_distance']:
            go_score += 0.55
        elif s.distance <= 5:
            go_score += 0.2
        if trailing:
            go_score += 0.15
        if late:
            go_score += 0.15
        if s.yardline_100 <= RULES['fourth_down_go_threshold_yardline']:
            go_score += 0.1
        if self.rng.random() < clamp(go_score, 0.05, 0.85):
            return 'go'
        if s.yardline_100 <= 45:
            return 'field_goal'
        return 'punt'

    def sample_outcome(self, action):
        s = self.state
        key = (action, bucket_down(s.down), bucket_distance(s.distance), bucket_field(s.yardline_100))
        g = OUTCOME_GROUPS.get(key)
        if g is None:
            g = GLOBAL_OUTCOME_GROUPS.get(action)
        if g is None or len(g) == 0:
            return self.fallback_outcome(action)
        row = g.iloc[self.rng.integers(0, len(g))].to_dict()
        row['action'] = action
        return row

    def fallback_outcome(self, action):
        s = self.state
        if action == 'run':
            y = int(np.clip(self.rng.normal(4.2, 5.0), -8, 40))
            return {'action': 'run', 'yards_gained': y, 'rush_attempt': 1, 'first_down': int(y >= s.distance), 'touchdown': int(s.yardline_100 - y <= 0), 'fumble_lost': int(self.rng.random() < RULES['fumble_on_rush_rate']), 'elapsed_seconds': self.rng.integers(22, 40)}
        if action == 'pass':
            comp = self.rng.random() < 0.64
            if comp:
                y = int(np.clip(self.rng.normal(7.0, 10.0), -5, 70))
            else:
                y = 0
            sack = self.rng.random() < CAL.get('sack_rate', 0.06) and (not comp)
            interception = self.rng.random() < CAL.get('int_rate', 0.025) and (not sack) and comp
            return {'action': 'pass', 'yards_gained': y if not interception else 0, 'pass_attempt': 1, 'complete_pass': int(comp and (not interception)), 'incomplete_pass': int(not comp and (not sack)), 'sack': int(sack), 'interception': int(interception), 'first_down': int(comp and y >= s.distance), 'touchdown': int(comp and s.yardline_100 - y <= 0), 'fumble_lost': int(sack and self.rng.random() < RULES['fumble_on_sack_rate']), 'elapsed_seconds': self.rng.integers(18, 38)}
        if action == 'punt':
            dist = int(np.clip(self.rng.normal(46, 8), 20, 70))
            touchback = int(s.yardline_100 - dist <= 20)
            return {'action': 'punt', 'punt_attempt': 1, 'yards_gained': 0, 'return_yards': int(max(0, self.rng.normal(8, 8))), 'touchback': touchback, 'punt_blocked': int(self.rng.random() < RULES['blocked_punt_rate']), 'elapsed_seconds': self.rng.integers(30, 45)}
        return {'action': action, 'field_goal_attempt': 1, 'field_goal_result': 'made', 'yards_gained': 0, 'elapsed_seconds': 5}

    def fg_success_probability(self, distance):
        keys = sorted(RULES['fg_base_success'])
        if distance <= keys[0]:
            return RULES['fg_base_success'][keys[0]]
        if distance >= keys[-1]:
            return RULES['fg_base_success'][keys[-1]]
        for a, b in zip(keys[:-1], keys[1:]):
            if a <= distance <= b:
                pa = RULES['fg_base_success'][a]
                pb = RULES['fg_base_success'][b]
                frac = (distance - a) / (b - a)
                return pa + frac * (pb - pa)
        return 0.7

    def attempt_fg(self):
        s = self.state
        distance = int(clamp(s.yardline_100 + 17, 18, 70))
        p = self.fg_success_probability(distance)
        made = self.rng.random() < p
        blocked = self.rng.random() < RULES['blocked_fg_rate'] if not made else False
        self.record_kicking(made=made, attempt=True)
        elapsed = 6
        self.advance_clock(elapsed, stoppage=True)
        if made:
            self.score(s.possession, 3)
            self.end_drive(reason='field_goal', turnover=False, kickoff=True)
            return 'fg_made'
        self.swap_possession()
        self.start_drive(start_yardline=100 - s.yardline_100)
        return 'fg_missed'

    def record_kicking(self, made, attempt=True):
        d = self.roster(self.state.possession)
        if d.empty:
            return
        candidates = d[d.get('fg_att', 0).fillna(0) > 0] if 'fg_att' in d.columns else d.iloc[0:0]
        if candidates.empty:
            return
        k = candidates.iloc[0]
        self.record_player(k, 'fg_att', 1 if attempt else 0)
        self.record_player(k, 'fg_made', 1 if made else 0)
        self.record_player(k, 'fg_missed', 0 if made else 1)

    def advance_clock(self, seconds, stoppage=False):
        seconds = int(max(0, seconds))
        while seconds > 0 and self.state.game_seconds_remaining > 0:
            qtake = min(seconds, self.state.quarter_seconds_remaining)
            self.state.quarter_seconds_remaining -= qtake
            self.state.half_seconds_remaining = max(0, self.state.half_seconds_remaining - qtake)
            self.state.game_seconds_remaining = max(0, self.state.game_seconds_remaining - qtake)
            seconds -= qtake
            if self.state.quarter_seconds_remaining <= 0:
                self.end_quarter()
                if self.state.game_over:
                    break
        if self.state.half in (1, 2) and self.state.half_seconds_remaining <= 120:
            self.state.two_minute_warning_used = True

    def end_quarter(self):
        s = self.state
        if s.quarter >= 4:
            self.end_regulation()
            return
        s.quarter += 1
        s.quarter_seconds_remaining = 900
        if s.quarter == 3:
            s.half = 2
            s.half_seconds_remaining = 1800
            s.two_minute_warning_used = False
            s.home_timeouts = RULES['timeouts_per_half']
            s.away_timeouts = RULES['timeouts_per_half']
            s.possession = s.second_half_kickoff_team
            s.defense = s.home_team if s.possession == s.away_team else s.away_team
            self.start_drive(start_yardline=75)

    def end_regulation(self):
        s = self.state
        if s.home_score != s.away_score:
            s.game_over = True
            return
        if not RULES['regular_season_ot_enabled']:
            s.game_over = True
            return
        s.overtime = True
        s.quarter = 5
        s.half = 3
        s.quarter_seconds_remaining = RULES['max_ot_seconds']
        s.half_seconds_remaining = RULES['max_ot_seconds']
        s.game_seconds_remaining = RULES['max_ot_seconds']
        s.home_timeouts = RULES['ot_timeouts_per_team']
        s.away_timeouts = RULES['ot_timeouts_per_team']
        if self.rng.random() < 0.5:
            s.possession = s.home_team
            s.defense = s.away_team
        else:
            s.possession = s.away_team
            s.defense = s.home_team
        self.start_drive(start_yardline=75)

    def start_drive(self, start_yardline=75):
        s = self.state
        s.drive_number += 1
        s.down = 1
        s.distance = 10
        s.yardline_100 = int(clamp(start_yardline, 1, 99))
        s.drive_start_seconds = s.game_seconds_remaining
        s.drive_start_yardline = s.yardline_100
        s.validate()

    def end_drive(self, reason, turnover=False, kickoff=False):
        s = self.state
        elapsed = s.drive_start_seconds - s.game_seconds_remaining
        s.drive_log.append({'drive': s.drive_number, 'team': s.possession, 'opponent': s.defense, 'start_yardline': s.drive_start_yardline, 'end_yardline': s.yardline_100, 'elapsed_seconds': elapsed, 'reason': reason, 'turnover': turnover, 'home_score': s.home_score, 'away_score': s.away_score})
        if kickoff:
            s.possession = s.home_team if s.possession == s.away_team else s.away_team
            s.defense = s.home_team if s.possession == s.away_team else s.away_team
            self.start_drive(75)

    def maybe_penalty(self):
        rate = CAL.get('penalty_rate', RULES['penalty_rate'])
        if self.rng.random() >= rate:
            return None
        offensive = self.rng.random() < RULES['offensive_penalty_share']
        accepted = self.rng.random() < RULES['accepted_penalty_rate']
        yards = int(self.rng.choice(RULES['penalty_yard_choices'], p=[0.35, 0.45, 0.2]))
        team = self.state.possession if offensive else self.state.defense
        if not accepted:
            return {'accepted': False, 'team': team, 'yards': 0, 'clock_stoppage': True}
        return {'accepted': True, 'team': team, 'yards': yards, 'clock_stoppage': True, 'offensive': offensive}

    def execute_play(self):
        s = self.state
        s.validate()
        s.play_number += 1
        if is_two_minute_warning(s):
            s.two_minute_warning_used = True
        action = self.model_action()
        if action == 'field_goal':
            return self.attempt_fg()
        if action == 'punt':
            return self.execute_punt()
        if action == 'go':
            action = self.go_play_action()
        penalty = self.maybe_penalty()
        outcome = self.sample_outcome(action)
        yards = int(round(safe_float(outcome.get('yards_gained'), 0)))
        yards = int(clamp(yards, -s.yardline_100, 100 - s.yardline_100))
        qb = self.choose_qb(s.possession)
        rusher = None
        receiver = None
        if action == 'run':
            rusher = self.choose_rusher(s.possession)
            self.record_player(rusher, 'rushing_attempts', 1)
            self.record_player(rusher, 'rushing_yards', max(0, yards))
            if safe_float(outcome.get('touchdown')) > 0:
                self.record_player(rusher, 'rushing_tds', 1)
        elif action == 'pass':
            receiver = self.choose_receiver(s.possession)
            self.record_player(qb, 'pass_attempts', 1)
            if safe_float(outcome.get('complete_pass')) > 0:
                self.record_player(qb, 'completions', 1)
                self.record_player(qb, 'passing_yards', max(0, yards))
                self.record_player(receiver, 'receptions', 1)
                self.record_player(receiver, 'targets', 1)
                self.record_player(receiver, 'receiving_yards', max(0, yards))
            else:
                self.record_player(receiver, 'targets', 1)
            if safe_float(outcome.get('interception')) > 0:
                self.record_player(qb, 'interceptions', 1)
            if safe_float(outcome.get('sack')) > 0:
                self.record_player(qb, 'sacks', 1)
            if safe_float(outcome.get('touchdown')) > 0:
                self.record_player(qb, 'passing_tds', 1)
                self.record_player(receiver, 'receiving_tds', 1)
        penalty_yards = 0
        if penalty is not None and penalty['accepted']:
            penalty_yards = int(penalty['yards'])
            if penalty['offensive']:
                yards -= penalty_yards
            else:
                yards += penalty_yards
            yards = int(clamp(yards, -s.yardline_100, 100 - s.yardline_100))
        touchdown = safe_float(outcome.get('touchdown')) > 0 or s.yardline_100 - yards <= 0
        interception = safe_float(outcome.get('interception')) > 0
        fumble_lost = safe_float(outcome.get('fumble_lost')) > 0
        first_down = safe_float(outcome.get('first_down')) > 0 or yards >= s.distance
        elapsed = safe_float(outcome.get('elapsed_seconds'), self.rng.integers(20, 38))
        hurry = clock_hurry_factor(s)
        score_factor = score_hurry_factor(s)
        if hurry * score_factor > 1.2:
            elapsed = min(elapsed, 24)
        elif score_factor < 0.9:
            elapsed = max(elapsed, 30)
        elapsed = int(clamp(elapsed * self.pace[s.possession], 5, 45))
        self.advance_clock(elapsed, stoppage=penalty is not None or outcome.get('incomplete_pass', 0))
        s.play_log.append({'play': s.play_number, 'quarter': s.quarter, 'clock': s.quarter_seconds_remaining, 'team': s.possession, 'defense': s.defense, 'down': s.down, 'distance': s.distance, 'yardline_100_before': s.yardline_100, 'action': action, 'yards': yards, 'first_down': int(first_down), 'touchdown': int(touchdown), 'interception': int(interception), 'fumble_lost': int(fumble_lost), 'penalty': int(penalty is not None), 'penalty_yards': penalty_yards, 'elapsed_seconds': elapsed})
        if interception or fumble_lost:
            old_team = s.possession
            self.swap_possession()
            return_yards = int(max(0, self.rng.normal(7, 9)))
            s.yardline_100 = int(clamp(100 - min(100, max(0, s.yardline_100)) + return_yards, 1, 99))
            self.end_drive(reason='interception' if interception else 'fumble', turnover=True)
            self.start_drive(start_yardline=s.yardline_100)
            return 'turnover'
        if touchdown:
            self.score(s.possession, 6)
            trailing = self.state.defense_score - self.state.offense_score
            two_rate = RULES['two_point_base_rate_after_td']
            if trailing <= 0 and s.game_seconds_remaining < 900:
                two_rate += 0.05
            if self.rng.random() < two_rate:
                self.score(s.possession, 2)
                self.record_two_point(s.possession)
            else:
                self.score(s.possession, 1)
                self.record_pat(s.possession)
            self.end_drive(reason='touchdown', turnover=False, kickoff=True)
            return 'touchdown'
        if s.yardline_100 >= 99 and yards < -1:
            self.score(s.defense, 2)
            self.end_drive(reason='safety', turnover=True, kickoff=True)
            return 'safety'
        new_yardline = int(clamp(s.yardline_100 - yards, 1, 99))
        s.yardline_100 = new_yardline
        if first_down:
            s.down = 1
            s.distance = min(10, s.yardline_100)
        else:
            s.distance = max(1, s.distance - yards)
            s.down += 1
        if s.down > 4:
            self.swap_possession()
            self.end_drive(reason='turnover_on_downs', turnover=True)
            self.start_drive(start_yardline=100 - s.yardline_100)
            return 'turnover_on_downs'
        s.validate()
        return action

    def go_play_action(self):
        s = self.state
        p = {'run': 0.5, 'pass': 0.5}
        if s.distance <= 2:
            p['run'] = 0.62
            p['pass'] = 0.38
        if s.game_seconds_remaining <= 180:
            p['run'] = 0.3
            p['pass'] = 0.7
        return self.rng.choice(['run', 'pass'], p=[p['run'], p['pass']])

    def execute_punt(self):
        s = self.state
        distance = int(clamp(self.rng.normal(45, 8), 25, 70))
        blocked = self.rng.random() < RULES['blocked_punt_rate']
        if blocked:
            return self.execute_punt_block()
        landing = s.yardline_100 - distance
        touchback = landing <= 20
        if touchback:
            return_yards = 0
            new_yardline = 80
        else:
            return_yards = int(max(0, self.rng.normal(7, 8)))
            new_yardline = int(clamp(100 - landing - return_yards, 5, 95))
        self.advance_clock(int(self.rng.integers(32, 48)), stoppage=True)
        self.swap_possession()
        self.end_drive(reason='punt', turnover=True)
        self.start_drive(start_yardline=new_yardline)
        return 'punt'

    def execute_punt_block(self):
        s = self.state
        self.advance_clock(int(self.rng.integers(5, 20)), stoppage=True)
        self.swap_possession()
        start = int(clamp(100 - s.yardline_100 + self.rng.integers(-5, 16), 1, 99))
        self.end_drive(reason='blocked_punt', turnover=True)
        self.start_drive(start)
        return 'blocked_punt'

    def record_pat(self, team):
        d = self.roster(team)
        if d.empty:
            return
        candidates = d[d['pat_att'].fillna(0) > 0] if 'pat_att' in d.columns else d
        if candidates.empty:
            return
        k = candidates.iloc[0]
        self.record_player(k, 'pat_att', 1)
        self.record_player(k, 'pat_made', 1)

    def record_two_point(self, team):
        if self.rng.random() < 0.55:
            p = self.choose_receiver(team)
            self.record_player(p, 'two_point_conversions', 1)
        else:
            p = self.choose_rusher(team)
            self.record_player(p, 'two_point_conversions', 1)

    def kickoff(self, receiving_team):
        s = self.state
        touchback = self.rng.random() < 0.58
        if touchback:
            start = RULES['touchback_start_yardline']
        else:
            start = int(clamp(self.rng.normal(27, 8), 10, 45))
        s.possession = receiving_team
        s.defense = s.home_team if receiving_team == s.away_team else s.away_team
        self.advance_clock(5, stoppage=True)
        self.start_drive(start_yardline=start)

    def run(self):
        s = self.state
        self.kickoff(s.possession)
        safety_counter = 0
        max_plays = 220
        while not s.game_over:
            safety_counter += 1
            if safety_counter > max_plays:
                raise RuntimeError(f'MAX_PLAY_LIMIT seed={self.seed} plays={s.play_number} clock={s.game_seconds_remaining}')
            if s.game_seconds_remaining <= 0:
                self.end_regulation()
                if not s.overtime:
                    break
                continue
            if s.quarter_seconds_remaining <= 0:
                self.end_quarter()
                continue
            self.execute_play()
            if s.overtime:
                if s.home_score != s.away_score:
                    s.game_over = True
                    break
                if s.game_seconds_remaining <= 0:
                    s.game_over = True
                    break
        s.game_over = True
        return self.result()

    def result(self):
        s = self.state
        stats = pd.DataFrame(list(self.player_stats.values()))
        if not stats.empty:
            stats = stats.fillna(0)
        team_stats = {self.home_team: {'points': s.home_score}, self.away_team: {'points': s.away_score}}
        return {'home_team': self.home_team, 'away_team': self.away_team, 'home_score': s.home_score, 'away_score': s.away_score, 'plays': len(s.play_log), 'drives': len(s.drive_log), 'penalties': int(sum((x['penalty'] for x in s.play_log))), 'penalty_yards': int(sum((x['penalty_yards'] for x in s.play_log))), 'timeouts_home_used': 3 - s.home_timeouts, 'timeouts_away_used': 3 - s.away_timeouts, 'home_timeouts_remaining': s.home_timeouts, 'away_timeouts_remaining': s.away_timeouts, 'game_seconds_remaining': s.game_seconds_remaining, 'overtime': s.overtime, 'drive_log': pd.DataFrame(s.drive_log), 'play_log': pd.DataFrame(s.play_log), 'player_box': stats, 'team_stats': team_stats}
t0 = time.time()
elapsed = time.time() - t0