"""
Water quantity model for the sewer-overflow columns (Set 4, QUU)
================================================================

"""

import os
import copy
import datetime

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


COLUMN_DIAMETER = 0.300
PONDING_DEPTH = 0.150

DESIGNS = {
    'short': {'Df': 0.40, 'Dsz': 0.40, 'infiltration_mm_h': 520.0, 'S0_sensor': None},
    'tall':  {'Df': 0.70, 'Dsz': 0.70, 'infiltration_mm_h': 430.0, 'S0_sensor': None},
}

POROSITY_FILTER = 0.40
POROSITY_SZ = 0.40
SH = 0.10
SW = 0.07
SS = 0.37
SFC = 0.40
B_EXPONENT = 10

ET0_M_PER_DAY = 0.006
KC = 1.0

EVENTS = {
    'average': {'volume_L': 20.0, 'duration_h': 1.0, 'dry_days': 4.0,
                'sample_interval_L': 5.0, 'n_samples': 3, 'record_h': 10.0},
}

SPINUP_CYCLES = 2
SPINUP_DOSE = {'volume_L': 20.0, 'duration_h': 1.0}

DT = 30.0
DT_DRY = 300.0
SETTLE_HOURS = 6.0

N_SIMULATIONS = 2000
SEED = 42
KF_RANGE_FACTOR = (0.5, 1.5)
PARAM_RANGES = {
    'nf':  (0.30, 0.45),
    'nsz': (0.30, 0.45),
    'Ss':  (0.35, 0.45),
    'Sfc': (0.37, 0.61),
    'b':   (10, 14),
}
PARAM_CORRELATIONS = [('Kf', 'nf', 0.5), ('nf', 'nsz', 0.7)]
INFLOW_UNCERTAINTY = 0.10

OUTPUT_FOLDER = 'MPiRe_Plants_QUU_output'
SHOW_PLOTS = False


class MPiReQuantityModel:
    """
    Initialize the MPiRe quantity model.
    :param params: Dictionary of model parameters
    :param use_gpu: Boolean to choose GPU (True) or CPU (False) operations
    """

    def __init__(self, params, use_gpu=False):
        self.params = params
        self.simulation_stats = {
            'max_mass_balance_error': 0.0,
            'adaptive_timesteps': [],
            'iterations': 0
        }

        if 'Sw' not in self.params:
            if 'media_type' in self.params and self.params['media_type'] == 'loamy_sand':
                self.params['Sw'] = 0.07
            else:
                self.params['Sw'] = 0.05

        if 'Ss' not in self.params:
            if 'flagPIPE' in self.params and self.params['flagPIPE'] == 0:
                self.params['Ss'] = 0.22
            else:
                self.params['Ss'] = 0.37

        if 'Kc' not in self.params:
            self.params['Kc'] = 1

        if 'ET0' not in self.params:
            self.params['ET0'] = 0.006

        self.params['ET0_per_second'] = self.params['ET0'] / 86400

        self.xp = np

    def calculate_evapotranspiration(self, S, hsz, hp):
        """
        Calculate evapotranspiration based on the FAO-56 approach (Shen et al., 2018).

        Parameters:
        - S: Filter saturation [-]
        - hsz: Submerged zone depth [m]
        - hp: Ponding depth [m]

        Returns:
        - Qet: Total evapotranspiration from filter media [m³/s]
        - Qet_usz: Evapotranspiration from unsaturated zone [m³/s]
        - Qet_sz: Evapotranspiration from saturated zone [m³/s]
        - Qet_pond: Evaporation from ponding zone [m³/s]
        """
        Sw = self.params['Sw']
        Ss = self.params['Ss']
        Kc = self.params['Kc']
        ET0 = self.params['ET0_per_second']
        A = self.params['Af']
        Ap = self.params['Ap']
        nusz = self.params['nf']
        nsz = self.params['nsz']
        husz = self.params['Df']

        if nusz * husz + nsz * hsz > 0:
            Sentire = (S * nusz * husz + nsz * hsz) / (nusz * husz + nsz * hsz)
        else:
            Sentire = 0

        if Sentire <= Sw:
            Qet = 0.0
        elif Sentire <= Ss:
            Qet = A * Kc * ET0 * (Sentire - Sw) / (Ss - Sw)
        else:
            Qet = A * Kc * ET0

        Qet_pond = 0.0
        if hp > 0:
            Qet_pond = Ap * Kc * ET0

        if S * nusz * husz + nsz * hsz > 0:
            Qet_usz = Qet * (S * nusz * husz) / (S * nusz * husz + nsz * hsz)
            Qet_sz = Qet - Qet_usz
        else:
            Qet_usz = 0.0
            Qet_sz = 0.0

        return Qet, Qet_usz, Qet_sz, Qet_pond

    def calculate_flows(self, hp, Qin, S, hsz, dt):
        """
        Calculate all flow rates and state updates for a single timestep.

        Parameters:
        - hp: Ponding depth [m]
        - Qin: Inflow rate [m³/s]
        - S: Filter saturation [-]
        - hsz: Submerged zone depth [m]
        - dt: Timestep [s]

        Returns:
        - Dictionary of flow rates and updated states
        """
        Qet, Qet_usz, Qet_sz, Qet_pond = self.calculate_evapotranspiration(S, hsz, hp)

        Ss = self.params['Ss']
        Sfc = self.params['Sfc']
        Emax = Qet / self.params['Af'] if self.params['Af'] > 0 else 0.0001 / 86400

        if Sfc != Ss:
            self.params['Cr'] = 4 * Emax / (2.5 * (Sfc - Ss) ** 2)
        else:
            self.params['Cr'] = 0

        Qpf = self.calc_Qpf(hp, S, hsz, dt, Qin)
        Qinfp = self.calc_Qinfp(hp, dt, Qin, Qpf)
        Qover = self.calc_Qover(hp, Qin, Qpf, Qinfp, dt)
        Qhc = self.calc_Qhc(S, hsz, dt)
        Qfs = self.calc_Qfs(S, hsz, dt, Qpf, Qhc, hp)
        Qinfsz = self.calc_Qinfsz(hsz, dt, Qfs, Qhc)
        Qpipe = self.calc_Qpipe(hsz, dt, Qfs, Qhc, Qinfsz, Qet_sz)

        hp_new = self.update_ponding_depth(hp, Qin, Qpf, Qover, Qinfp, Qet_pond, dt)
        S_new = self.update_filter_saturation(S, Qpf, Qhc, Qfs, Qet_usz, dt)
        hsz_new = self.update_submerged_zone_depth(hsz, Qfs, Qhc, Qinfsz, Qpipe, Qet_sz, dt)

        return {
            'Qin': Qin,
            'Qpf': Qpf,
            'Qover': Qover,
            'Qinfp': Qinfp,
            'Qhc': Qhc,
            'Qfs': Qfs,
            'Qinfsz': Qinfsz,
            'Qpipe': Qpipe,
            'Qet': Qet,
            'Qet_usz': Qet_usz,
            'Qet_sz': Qet_sz,
            'Qet_pond': Qet_pond,
            'hp_new': hp_new,
            'S_new': S_new,
            'hsz_new': hsz_new
        }

    def calc_Qpf(self, hp, S, hsz, dt, Qin):
        """
        Calculate flow rate from ponding to filter.

        Returns:
        - Qpf: Ponding to filter flow rate [m³/s]
        """
        Kf = self.params['Kf']
        Af = self.params['Af']
        Df = self.params['Df']
        nf = self.params['nf']
        nsz = self.params['nsz']
        Dsz = self.params['Dsz']
        Ap = self.params['Ap']
        flagPIPE = self.params['flagPIPE']

        V_pond = hp * Ap
        V_inflow = Qin * dt
        V_available = V_pond + V_inflow

        infiltration_capacity = Kf * (hp + Df) * Af / Df
        V_infiltration_capacity = infiltration_capacity * dt

        storage_capacity_volume = ((1 - S) * nf * Df * Af +
                                 (1 - hsz / Dsz) * nsz * Dsz * Af)

        if flagPIPE == 0:
            V_infiltration_capacity = min(V_infiltration_capacity, storage_capacity_volume)

        V_Qpf = min(V_available, V_infiltration_capacity)
        V_Qpf = max(V_Qpf, 0.0)
        Qpf = V_Qpf / dt
        return Qpf

    def calc_Qinfp(self, hp, dt, Qin, Qpf):
        """
        Calculate infiltration from pond to surrounding soil (zero if lined).

        Returns:
        - Qinfp: Infiltration from pond to surrounding soil [m³/s]
        """
        if self.params['lined']:
            return 0.0
        else:
            Ks = self.params['Ks']
            Ap = self.params['Ap']
            Af = self.params['Af']
            Cs = self.params['Cs']
            Pp = self.params['Pp']
            available_water = max(hp * Ap / dt + (Qin - Qpf), 0.0)
            infiltration_capacity = Ks * (Cs * Pp * hp + (Ap - Af))
            return min(infiltration_capacity, available_water)

    def calc_Qover(self, hp, Qin, Qpf, Qinfp, dt):
        """
        Overflow (pond → weir) – Shen et al. 2018, Eq. (15) logic.
        • Looks ahead one step when hp ≤ hW.
        • Caps flow so it cannot discharge more volume than
          actually lies above the weir during this Δt.
        """
        kWeir = self.params['CQ']
        wWeir = self.params['B']
        hW    = self.params['hover']
        Ap    = self.params['Ap']
        g     = self.params['g']

        if hp <= hW:
            hp_pred = hp + (Qin - Qpf - Qinfp) * dt / Ap
            if hp_pred <= hW:
                return 0.0

            head_avg = 0.5 * (hp_pred - hW)
            weir_Q   = kWeir * wWeir * (2 * g) ** 0.5 * head_avg ** 1.5

            max_Q    = (hp_pred - hW) * Ap / dt
            return min(weir_Q, max_Q)

        def f(Q):
            hp_new = hp + (Qin - Qpf - Qinfp - Q) * dt / Ap
            head   = max(hp_new - hW, 0.0)
            return kWeir * wWeir * (2 * g) ** 0.5 * head ** 1.5 - Q

        head_now  = hp - hW
        Q_init    = kWeir * wWeir * (2 * g) ** 0.5 * head_now ** 1.5
        Q_upper   = max(Q_init * 10, (hp - hW) * Ap / dt)
        return self.regula_falsi(f, 0.0, Q_upper)

    def calc_Qhc(self, S, hsz, dt):
        """
        Calculate capillary rise flow rate.

        Returns:
        - Qhc: Capillary rise flow rate [m³/s]
        """
        Ss = self.params['Ss']
        Sfc = self.params['Sfc']
        Cr = self.params['Cr']
        Af = self.params['Af']
        nf = self.params['nf']
        Df = self.params['Df']
        nsz = self.params['nsz']

        if self.params['Dsz'] == 0 or hsz <= 0 or S <= Ss or S >= Sfc:
            Qhc = 0.0
        else:
            capillary_rise = Af * Cr * (S - Ss) * (Sfc - S)

            available_storage = (1 - S) * nf * Df * Af / dt
            available_water = hsz * nsz * Af / dt

            Qhc = min(capillary_rise, available_water, available_storage)
            Qhc = max(Qhc, 0.0)

        return Qhc

    def calc_Qfs(self, S, hsz, dt, Qpf, Qhc, hp):
        """
        Calculate flow rate from the filter to the submerged zone.

        Drainage falls smoothly to zero between field capacity and the
        hygroscopic point.
        """
        Kf = self.params['Kf']
        Af = self.params['Af']
        Df = self.params['Df']
        nf = self.params['nf']
        b = self.params['b']
        Sfc = self.params['Sfc']
        Sh = self.params['Sh']
        nsz = self.params['nsz']
        Dsz = self.params['Dsz']
        flagPIPE = self.params['flagPIPE']

        S_est = max(0.0, min(1.0, S + (Qpf * dt) / (nf * Df * Af)))

        if S_est <= Sh:
            drainage_factor = 0.0
        elif S_est < Sfc:

            drainage_factor = (S_est - Sh) / (Sfc - Sh)
        else:
            drainage_factor = 1.0

        darcy_cap = Kf * Af * (hp + Df) / Df * (S_est ** b) * drainage_factor

        avail_up = max((S - Sh) * nf * Df * Af / dt + Qpf + Qhc, 0.0)

        Qfs = min(darcy_cap, avail_up)

        if flagPIPE == 0:
            down_storage = max(Dsz - hsz, 0.0) * nsz * Af / dt
            Qfs = min(Qfs, down_storage + Qhc)

        return max(Qfs, 0.0)

    def calc_Qinfsz(self, hsz, dt, Qfs, Qhc):
        """
        Calculate infiltration from submerged zone to surrounding soil (zero if lined).

        Returns:
        - Qinfsz: Infiltration from submerged zone [m³/s]
        """
        if self.params['lined']:
            return 0.0
        else:
            Ks = self.params['Ks']
            Af = self.params['Af']
            Cs = self.params['Cs']
            Psz = self.params['Psz']
            Dsz = self.params['Dsz']
            nsz = self.params['nsz']

            infiltration_capacity = Ks * (Af + Cs * Psz * hsz)
            available_water = max(Af * nsz * hsz / dt + Qfs - Qhc, 0.0)
            return min(infiltration_capacity, available_water)

    def calc_Qpipe(self, hsz, dt, Qfs, Qhc, Qinfsz, Qet_sz):
        """
        Calculate pipe outflow rate.

        Returns:
        - Qpipe: Pipe outflow rate [m³/s]
        """
        hpipe = self.params['hpipe']
        Af = self.params['Af']
        nsz = self.params['nsz']

        if self.params['flagPIPE'] == 0:
            return 0.0
        else:
            available_water = max((hsz - hpipe) * Af * nsz / dt + Qfs - Qhc - Qinfsz - Qet_sz, 0.0)
            return available_water

    def update_ponding_depth(self, hp, Qin, Qpf, Qover, Qinfp, Qet_pond, dt):
        """
        Update ponding depth based on water balance including evaporation.

        Parameters:
        - hp: Ponding depth [m]
        - Qin: Inflow rate [m³/s]
        - Qpf: Ponding to filter flow rate [m³/s]
        - Qover: Overflow rate [m³/s]
        - Qinfp: Infiltration from pond to surrounding soil [m³/s]
        - Qet_pond: Evaporation from pond surface [m³/s]
        - dt: Timestep [s]

        Returns:
        - hp_new: Updated ponding depth [m]
        """
        Ap = self.params['Ap']
        V_pond = hp * Ap
        V_change = (Qin - Qpf - Qover - Qinfp - Qet_pond) * dt
        V_pond_new = V_pond + V_change
        hp_new = V_pond_new / Ap
        return max(0, hp_new)

    def update_filter_saturation(self, S, Qpf, Qhc, Qfs, Qet_usz, dt):
        """
        Update filter saturation based on water balance.

        Returns:
        - S_new: Updated filter saturation [-]
        """
        nf = self.params['nf']
        Df = self.params['Df']
        Af = self.params['Af']
        S_new = S + (Qpf + Qhc - Qfs - Qet_usz) * dt / (nf * Df * Af)
        return float(self.xp.clip(S_new, 0.0, 1.0))

    def update_submerged_zone_depth(self, hsz, Qfs, Qhc, Qinfsz, Qpipe, Qet_sz, dt):
        """
        Update submerged zone depth based on water balance.

        Returns:
        - hsz_new: Updated submerged zone depth [m]
        """
        nsz = self.params['nsz']
        Af = self.params['Af']
        hsz_new = hsz + (Qfs - Qhc - Qinfsz - Qpipe - Qet_sz) * dt / (nsz * Af)
        return float(self.xp.clip(hsz_new, 0.0, self.params['Dsz']))

    def regula_falsi(self, f, a, b, tol=1e-8, max_iter=50):
        """
        Regula falsi root finding (Illinois variant).
        """
        fa = f(a)
        fb = f(b)

        if fa * fb > 0:
            return a if abs(fa) < abs(fb) else b

        if fa > 0:
            a, b = b, a
            fa, fb = fb, fa

        side = 0
        c = a
        fc = fa

        for i in range(max_iter):
            if abs(fb - fa) < 1e-15:
                break

            c = (a * fb - b * fa) / (fb - fa)
            fc = f(c)

            if abs(fc) < tol or abs(b - a) < tol:
                return c

            if fc * fa < 0:
                b, fb = c, fc
                if side == -1:
                    fa /= 2
                side = -1
            else:
                a, fa = c, fc
                if side == 1:
                    fb /= 2
                side = 1

            if abs(b - a) < tol * max(abs(a), abs(b)):
                break

        return c

    def calculate_adaptive_timestep(self, hp, Qin, S, hsz, dt, max_change_threshold=0.05):
        """
        Calculate an adaptive timestep based on rate of change of state variables.

        Parameters:
        - hp, Qin, S, hsz: Current state
        - dt: Current timestep
        - max_change_threshold: Maximum allowable relative change

        Returns:
        - Adaptive timestep [s]
        """
        flows = self.calculate_flows(hp, Qin, S, hsz, dt)

        hp_change = abs(flows['hp_new'] - hp) / max(hp, 1e-6) if hp > 0 else abs(flows['hp_new'])
        S_change = abs(flows['S_new'] - S) / max(S, 1e-6)
        hsz_change = abs(flows['hsz_new'] - hsz) / max(hsz, 1e-6) if hsz > 0 else abs(flows['hsz_new'])

        max_change = max(hp_change, S_change, hsz_change)

        if max_change > max_change_threshold:
            factor = max_change_threshold / max_change
            new_dt = max(dt * factor, dt * 0.2)
        else:
            new_dt = min(dt * 1.2, dt * (max_change_threshold / max(max_change, 1e-10)))
            new_dt = min(new_dt, 10.0)

        return new_dt

    def run_simulation(self, inflow_series, initial_conditions, dt, total_time,
                       adaptive_timestep=False, max_change_threshold=0.05):
        """
        Run a single deterministic simulation with fixed or adaptive timestep.

        Parameters:
        - inflow_series: List of inflow rates [m³/s]
        - initial_conditions: Tuple (hp, S, hsz)
        - dt: Base timestep [s]
        - total_time: Total simulation time [s]
        - adaptive_timestep: Whether to use adaptive timestep
        - max_change_threshold: Maximum relative change for adaptive timestep

        Returns:
        - results_df: DataFrame of simulation results
        - mass_balance_info: Dictionary of mass balance information
        """
        results = []
        hp, S, hsz = initial_conditions
        current_time = 0.0
        current_dt = dt

        cumulative_inflow = 0.0
        cumulative_outflow = 0.0
        initial_storage = self.calculate_total_storage(hp, S, hsz)

        dt_local = dt
        inflow_len = len(inflow_series)

        def get_inflow_at_time(t):
            idx = int(t / dt_local)
            return inflow_series[0] if t < 0 else (0.0 if idx >= inflow_len else inflow_series[idx])

        step = 0
        while current_time < total_time:
            Qin = get_inflow_at_time(current_time)

            if adaptive_timestep:
                current_dt = self.calculate_adaptive_timestep(hp, Qin, S, hsz, current_dt, max_change_threshold)
                self.simulation_stats['adaptive_timesteps'].append(current_dt)
                if current_time + current_dt > total_time:
                    current_dt = total_time - current_time

            flows = self.calculate_flows(hp, Qin, S, hsz, current_dt)
            flows['time'] = current_time
            flows['dt'] = current_dt
            results.append(flows)

            cumulative_inflow += Qin * current_dt
            outflow = (
                flows['Qover']
                + flows.get('Qinfp', 0.0)
                + flows.get('Qinfsz', 0.0)
                + flows['Qpipe']
                + flows['Qet']
                + flows.get('Qet_pond', 0.0)
            )
            cumulative_outflow += outflow * current_dt

            hp = flows['hp_new']
            S = flows['S_new']
            hsz = flows['hsz_new']

            current_time += current_dt
            step += 1

        final_storage = self.calculate_total_storage(hp, S, hsz)
        storage_change = final_storage - initial_storage
        mass_balance_error = abs(cumulative_inflow - (cumulative_outflow + storage_change))
        mass_balance_error_percent = (mass_balance_error / cumulative_inflow * 100) if cumulative_inflow > 0 else 0.0

        self.simulation_stats['iterations'] += step
        self.simulation_stats['max_mass_balance_error'] = max(self.simulation_stats['max_mass_balance_error'],
                                                              mass_balance_error_percent)

        if mass_balance_error_percent > 1.0:
            print(f"WARNING: Mass balance error of {mass_balance_error_percent:.4f}% exceeds 1%.")

        mass_balance_info = {
            'cumulative_inflow': cumulative_inflow,
            'cumulative_outflow': cumulative_outflow,
            'initial_storage': initial_storage,
            'final_storage': final_storage,
            'storage_change': storage_change,
            'mass_balance_error': mass_balance_error,
            'mass_balance_error_percent': mass_balance_error_percent,
            'total_iterations': step
        }

        results_df = pd.DataFrame(results)
        if not results_df.empty:
            results_df.set_index('time', inplace=True)

        return results_df, mass_balance_info

    def parameter_sensitivity(self, param_name, param_values, inflow_series,
                              initial_conditions, dt, total_time):
        """
        Run parameter sensitivity analysis for a specific parameter.

        Parameters:
        - param_name: Name of parameter to analyze
        - param_values: List of parameter values to test
        - inflow_series: List of inflow rates [m³/s]
        - initial_conditions: Tuple (hp, S, hsz)
        - dt: Base timestep [s]
        - total_time: Total simulation time [s]

        Returns:
        - Dictionary of results for each parameter value
        """
        original_value = self.params.get(param_name)
        results = {}

        for value in tqdm(param_values, desc=f"Testing {param_name}"):
            self.params[param_name] = value

            sim_results, mass_balance = self.run_simulation(
                inflow_series, initial_conditions, dt, total_time)

            results[value] = {
                'results': sim_results,
                'mass_balance': mass_balance
            }

        if original_value is not None:
            self.params[param_name] = original_value

        return results

    def calculate_total_storage(self, hp, S, hsz):
        """
        Calculate total water storage in the system.

        Parameters:
        - hp: Ponding depth [m]
        - S: Filter saturation [-]
        - hsz: Submerged zone depth [m]

        Returns:
        - Total storage [m³]
        """
        Ap = self.params['Ap']
        Af = self.params['Af']
        nf = self.params['nf']
        Df = self.params['Df']
        nsz = self.params['nsz']

        ponding_storage = hp * Ap
        unsaturated_storage = S * nf * Df * Af
        saturated_storage = hsz * nsz * Af

        return ponding_storage + unsaturated_storage + saturated_storage


def overflow_consistency_check(series, h_weir_mm, tol_mm=0.1):
    """
    Overflow-consistency test on the recorded arrays.
    True  -> run is INVALID (overflow while the pond is below the weir)
    False -> run is OK
    """
    invalid = (series['Qover'] > 0) & (series['hp'] * 1000.0 < (h_weir_mm - tol_mm))
    return bool(invalid.any())


RECORD_COLUMNS = ['time_s', 'Qin', 'Qpf', 'Qover', 'Qfs', 'Qhc', 'Qpipe',
                  'Qet', 'Qet_pond', 'hp', 'S', 'hsz']
FLOW_COLUMNS = ['Qin', 'Qpf', 'Qover', 'Qfs', 'Qhc', 'Qpipe', 'Qet', 'Qet_pond']


def kf_from_infiltration(rate_mm_h, Df, hp=PONDING_DEPTH):
    """Convert an infiltration rate measured under ponding hp to Kf [mm/h]."""
    return rate_mm_h * Df / (hp + Df)


def base_params(design_name):
    """Base parameter set for one column design."""
    d = DESIGNS[design_name]
    area = np.pi * (COLUMN_DIAMETER / 2.0) ** 2
    kf_mm_h = kf_from_infiltration(d['infiltration_mm_h'], d['Df'])
    return {
        'Kf': kf_mm_h / 3600.0 / 1000.0,
        'nf': POROSITY_FILTER,
        'nsz': POROSITY_SZ,
        'Sh': SH,
        'Sw': SW,
        'Ss': SS,
        'Sfc': SFC,
        'b': B_EXPONENT,
        'Af': area,
        'Ap': area,
        'Df': d['Df'],
        'Dsz': d['Dsz'],
        'hover': PONDING_DEPTH,
        'hpipe': d['Dsz'],
        'CQ': 0.61,
        'B': 0.008,
        'g': 9.81,
        'Cr': 0.0,
        'flagPIPE': 1,
        'lined': True,
        'Ks': 0.0, 'Cs': 0.0, 'Psz': 0.0, 'Pp': 0.0,
        'Kc': KC,
        'ET0': ET0_M_PER_DAY,
    }


def draw_params(base, rng):
    """
    Return a new parameter dictionary with random Kf, nf, nsz, Ss, Sfc and b.
    The base dictionary is not modified. Correlated parameters are generated
    with a Cholesky decomposition.
    """
    p = copy.deepcopy(base)
    ranges = dict(PARAM_RANGES)
    ranges['Kf'] = (base['Kf'] * KF_RANGE_FACTOR[0], base['Kf'] * KF_RANGE_FACTOR[1])

    values = {name: rng.uniform(lo, hi) for name, (lo, hi) in ranges.items()}

    names = []
    for a, b_, _ in PARAM_CORRELATIONS:
        for n in (a, b_):
            if n not in names:
                names.append(n)
    if len(names) >= 2:
        corr = np.eye(len(names))
        for a, b_, r in PARAM_CORRELATIONS:
            i, j = names.index(a), names.index(b_)
            corr[i, j] = corr[j, i] = r
        try:
            z = np.linalg.cholesky(corr) @ rng.standard_normal(len(names))
            u = stats.norm.cdf(z)
            for k, n in enumerate(names):
                lo, hi = ranges[n]
                values[n] = lo + u[k] * (hi - lo)
        except np.linalg.LinAlgError:
            pass

    values['Sfc'] = max(values['Sfc'], values['Ss'] + 0.1)
    p.update(values)
    return p


def advance(model, state, Qin, duration_s, dt, record=None, t0=0.0):
    """Step the model with constant inflow Qin; optionally record each step."""
    hp, S, hsz = state
    n_steps = int(round(duration_s / dt))
    for i in range(n_steps):
        f = model.calculate_flows(hp, Qin, S, hsz, dt)
        hp, S, hsz = f['hp_new'], f['S_new'], f['hsz_new']
        if record is not None:
            record.append((t0 + (i + 1) * dt, Qin, f['Qpf'], f['Qover'], f['Qfs'],
                           f['Qhc'], f['Qpipe'], f['Qet'], f['Qet_pond'], hp, S, hsz))
    return hp, S, hsz


def crossing_time(time_s, cum_L, volume_L):
    """Time at which cumulative outflow reaches volume_L (NaN if never)."""
    if cum_L[-1] < volume_L:
        return np.nan
    i = int(np.searchsorted(cum_L, volume_L))
    if i == 0:
        return time_s[0] * volume_L / cum_L[0] if cum_L[0] > 0 else time_s[0]
    v0, v1 = cum_L[i - 1], cum_L[i]
    t0, t1 = time_s[i - 1], time_s[i]
    return t1 if v1 == v0 else t0 + (volume_L - v0) / (v1 - v0) * (t1 - t0)


def run_case(params, design_name, event_name, inflow_multiplier=1.0):
    """
    Spin-up with regular doses, then simulate and record the sampled event.
    Returns a dictionary with the recorded series and event summary values.
    """
    ev = EVENTS[event_name]
    model = MPiReQuantityModel(params)
    Dsz = params['Dsz']
    dry_s = ev['dry_days'] * 86400.0
    settle_s = min(SETTLE_HOURS * 3600.0, dry_s)

    state = (0.0, params['Sfc'], Dsz)
    q_spin = SPINUP_DOSE['volume_L'] * inflow_multiplier / 1000.0 / (SPINUP_DOSE['duration_h'] * 3600.0)
    for _ in range(SPINUP_CYCLES):
        state = advance(model, state, q_spin, SPINUP_DOSE['duration_h'] * 3600.0, DT)
        state = advance(model, state, 0.0, settle_s, DT)
        state = advance(model, state, 0.0, dry_s - settle_s, DT_DRY)

    s0 = DESIGNS[design_name].get('S0_sensor')
    if s0 is not None:
        state = (state[0], float(s0), state[2])
    hp0, S0, hsz0 = state
    storage0 = model.calculate_total_storage(hp0, S0, hsz0)

    dose_s = ev['duration_h'] * 3600.0
    total_s = ev['record_h'] * 3600.0
    q_event = ev['volume_L'] * inflow_multiplier / 1000.0 / dose_s
    rec = []
    state = advance(model, state, q_event, dose_s, DT, rec, 0.0)
    state = advance(model, state, 0.0, total_s - dose_s, DT, rec, dose_s)
    data = np.array(rec)
    series = {name: data[:, k] for k, name in enumerate(RECORD_COLUMNS)}

    cum = lambda q: np.cumsum(q) * DT * 1000.0
    series['cum_in_L'] = cum(series['Qin'])
    series['cum_pipe_L'] = cum(series['Qpipe'])
    series['cum_over_L'] = cum(series['Qover'])
    series['cum_et_L'] = cum(series['Qet'] + series['Qet_pond'])

    storage1 = model.calculate_total_storage(*state)
    v_in = series['cum_in_L'][-1]
    v_out = series['cum_pipe_L'][-1] + series['cum_over_L'][-1] + series['cum_et_L'][-1]
    mb_error = abs(v_in - v_out - (storage1 - storage0) * 1000.0)

    t, cp_ = series['time_s'], series['cum_pipe_L']
    sample_end = np.array([crossing_time(t, cp_, k * ev['sample_interval_L'])
                           for k in range(1, ev['n_samples'] + 1)])
    outflow_start = crossing_time(t, cp_, 0.05)

    summary = {
        'S_start': S0,
        'hsz_start_mm': hsz0 * 1000.0,
        'sz_water_start_L': hsz0 * params['nsz'] * params['Af'] * 1000.0,
        'usz_water_start_L': S0 * params['nf'] * params['Df'] * params['Af'] * 1000.0,
        'inflow_L': v_in,
        'pipe_outflow_L': series['cum_pipe_L'][-1],
        'overflow_L': series['cum_over_L'][-1],
        'et_L': series['cum_et_L'][-1],
        'max_ponding_mm': series['hp'].max() * 1000.0,
        'ponding_duration_min': float((series['hp'] > 1e-6).sum()) * DT / 60.0,
        'outflow_start_min': outflow_start / 60.0,
        'peak_pipe_flow_mL_s': series['Qpipe'].max() * 1e6,
        'mass_balance_error_pct': 100.0 * mb_error / v_in if v_in > 0 else 0.0,
    }
    return {'series': series, 'summary': summary, 'sample_end_s': sample_end,
            'outflow_start_s': outflow_start}


def run_ensemble(design_name, event_name, rng, n_sim=N_SIMULATIONS):
    """
    Baseline run plus n_sim Monte Carlo runs for one design and event.
    Runs that fail the overflow-consistency check are rejected.
    """
    base = base_params(design_name)
    baseline = run_case(copy.deepcopy(base), design_name, event_name)
    base_frame = _to_display_units(baseline['series'])
    cols = [c for c in base_frame.columns if c != 'time_min']

    stack = np.empty((n_sim, len(base_frame), len(cols)), dtype=np.float32)
    summaries, sample_end, outflow_start = [], [], []
    rejected = 0
    for _ in tqdm(range(n_sim), desc=f'{design_name} / {event_name}'):
        p = draw_params(base, rng)
        mult = rng.uniform(1.0 - INFLOW_UNCERTAINTY, 1.0 + INFLOW_UNCERTAINTY)
        run = run_case(p, design_name, event_name, mult)
        if overflow_consistency_check(run['series'], p['hover'] * 1000.0):
            rejected += 1
            continue
        stack[len(summaries)] = _to_display_units(run['series'])[cols].to_numpy(dtype=np.float32)
        summaries.append(run['summary'])
        sample_end.append(run['sample_end_s'])
        outflow_start.append(run['outflow_start_s'])

    accepted = len(summaries)
    if accepted == 0:
        raise RuntimeError('All simulations failed the overflow-consistency test!')
    ensemble = {
        'stack': stack[:accepted], 'cols': cols,
        'time_min': base_frame['time_min'].to_numpy(),
        'summaries': summaries,
        'sample_end_s': np.array(sample_end),
        'outflow_start_s': np.array(outflow_start),
        'accepted': accepted, 'rejected': rejected,
    }
    return base, baseline, ensemble


def _stats_1d(values):
    """Mean, SD, percentiles and the t-based 95% CI of the mean (NaN ignored)."""
    v = np.asarray(values, dtype=float)
    ok = v[~np.isnan(v)]
    if ok.size == 0:
        return dict(mean=np.nan, sd=np.nan, p2_5=np.nan, median=np.nan, p97_5=np.nan,
                    ci95_low=np.nan, ci95_high=np.nan)
    m, sd = ok.mean(), ok.std(ddof=1) if ok.size > 1 else 0.0
    margin = stats.t.ppf(0.975, max(ok.size - 1, 1)) * sd / np.sqrt(ok.size)
    return dict(mean=m, sd=sd, p2_5=np.percentile(ok, 2.5), median=np.median(ok),
                p97_5=np.percentile(ok, 97.5), ci95_low=m - margin, ci95_high=m + margin)


def summary_table(design_name, event_name, baseline, ensemble):
    rows = []
    for key, base_val in baseline['summary'].items():
        row = {'design': design_name, 'event': event_name, 'quantity': key, 'baseline': base_val}
        row.update(_stats_1d([s[key] for s in ensemble['summaries']]))
        rows.append(row)
    return pd.DataFrame(rows)


def sample_table(design_name, event_name, baseline, ensemble):
    """
    Timing of each outflow sample (S1, S2, ...).
    'sz_water_share' is the share of the sample that was already in the
    saturated zone before the event, assuming piston displacement (no mixing).
    It is an upper bound; a tanks-in-series model will give less.
    """
    ev = EVENTS[event_name]
    step = ev['sample_interval_L']
    sz0 = baseline['summary']['sz_water_start_L']
    end_runs = ensemble['sample_end_s'] / 60.0
    start_runs = np.column_stack([ensemble['outflow_start_s'] / 60.0, end_runs[:, :-1]])
    base_end = baseline['sample_end_s'] / 60.0
    base_start = np.concatenate([[baseline['outflow_start_s'] / 60.0], base_end[:-1]])

    rows = []
    for k in range(ev['n_samples']):
        v0, v1 = k * step, (k + 1) * step
        e = _stats_1d(end_runs[:, k])
        s = _stats_1d(start_runs[:, k])
        rows.append({
            'design': design_name, 'event': event_name, 'sample': f'S{k + 1}',
            'volume_from_L': v0, 'volume_to_L': v1,
            'start_min_baseline': base_start[k], 'end_min_baseline': base_end[k],
            'start_min_median': s['median'],
            'end_min_median': e['median'], 'end_min_p2_5': e['p2_5'], 'end_min_p97_5': e['p97_5'],
            'runs_filled_pct': 100.0 * np.mean(~np.isnan(end_runs[:, k])),
            'sz_water_share': float(np.clip((sz0 - v0) / step, 0.0, 1.0)),
        })
    return pd.DataFrame(rows)


def _to_display_units(series):
    """Flows in mL/s, depths in mm, time in minutes."""
    out = {'time_min': series['time_s'] / 60.0}
    for c in FLOW_COLUMNS:
        out[f'{c}_mL_s'] = series[c] * 1e6
    out['hp_mm'] = series['hp'] * 1000.0
    out['S'] = series['S']
    out['hsz_mm'] = series['hsz'] * 1000.0
    for c in ('cum_in_L', 'cum_pipe_L', 'cum_over_L', 'cum_et_L'):
        out[c] = series[c]
    return pd.DataFrame(out)


def ensemble_timeseries(ensemble):
    """Mean, SD, percentiles and CI of the mean at every recorded time."""
    stack, cols = ensemble['stack'], ensemble['cols']
    n = stack.shape[0]
    mean = stack.mean(axis=0, dtype=np.float64)
    sd = stack.std(axis=0, ddof=1, dtype=np.float64) if n > 1 else np.zeros(stack.shape[1:])
    margin = stats.t.ppf(0.975, max(n - 1, 1)) * sd / np.sqrt(n)
    p_lo, p_med, p_hi = np.percentile(stack, [2.5, 50, 97.5], axis=0)

    out = {'time_min': ensemble['time_min']}
    for k, c in enumerate(cols):
        out[f'{c}_mean'] = mean[:, k]
        out[f'{c}_sd'] = sd[:, k]
        out[f'{c}_p2_5'] = p_lo[:, k]
        out[f'{c}_median'] = p_med[:, k]
        out[f'{c}_p97_5'] = p_hi[:, k]
        out[f'{c}_ci95_low'] = mean[:, k] - margin[:, k]
        out[f'{c}_ci95_high'] = mean[:, k] + margin[:, k]
    return pd.DataFrame(out)


def parameter_table(design_name, base, ensemble):
    rows = [{'parameter': k, 'base_value': v, 'mc_low': None, 'mc_high': None} for k, v in base.items()]
    table = pd.DataFrame(rows).set_index('parameter')
    table['mc_low'] = table['mc_low'].astype(float)
    table['mc_high'] = table['mc_high'].astype(float)
    for name, (lo, hi) in PARAM_RANGES.items():
        table.loc[name, ['mc_low', 'mc_high']] = [lo, hi]
    table.loc['Kf', ['mc_low', 'mc_high']] = [base['Kf'] * KF_RANGE_FACTOR[0], base['Kf'] * KF_RANGE_FACTOR[1]]
    extra = pd.DataFrame({'base_value': {
        'Kf_mm_h': base['Kf'] * 3.6e6,
        'infiltration_rate_measured_mm_h': DESIGNS[design_name]['infiltration_mm_h'],
        'column_diameter_m': COLUMN_DIAMETER,
        'n_simulations': N_SIMULATIONS,
        'runs_accepted': ensemble['accepted'],
        'runs_rejected_overflow_check': ensemble['rejected'],
        'seed': SEED,
        'dt_s': DT,
        'dt_dry_s': DT_DRY,
        'spinup_cycles': SPINUP_CYCLES,
        'inflow_uncertainty': INFLOW_UNCERTAINTY,
    }})
    return pd.concat([table, extra]).reset_index().rename(columns={'index': 'parameter'})


def plot_case(design_name, event_name, baseline, ts, samples, folder):
    ev = EVENTS[event_name]
    t = ts['time_min'] / 60.0
    fig, axs = plt.subplots(4, 1, figsize=(9, 13), sharex=True)

    def band(ax, col, label, colour):
        ax.fill_between(t, ts[f'{col}_p2_5'], ts[f'{col}_p97_5'], color=colour, alpha=0.2, lw=0)
        ax.plot(t, ts[f'{col}_median'], color=colour, label=label)

    band(axs[0], 'Qin_mL_s', 'Inflow', 'tab:blue')
    band(axs[0], 'Qpipe_mL_s', 'Pipe outflow', 'tab:red')
    band(axs[0], 'Qover_mL_s', 'Overflow', 'tab:orange')
    axs[0].set_ylabel('Flow (mL/s)')
    axs[0].legend(frameon=False)

    band(axs[1], 'hp_mm', 'Ponding depth', 'tab:blue')
    axs[1].axhline(PONDING_DEPTH * 1000.0, ls='--', color='grey', lw=1, label='Overflow level')
    axs[1].set_ylabel('Ponding depth (mm)')
    axs[1].legend(frameon=False)

    band(axs[2], 'S', 'Filter saturation', 'tab:green')
    axs[2].set_ylabel('Saturation (-)')
    ax2 = axs[2].twinx()
    ax2.plot(t, ts['hsz_mm_median'], color='tab:purple', label='Saturated-zone level')
    ax2.set_ylabel('Saturated-zone level (mm)')
    handles = axs[2].get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    axs[2].legend(handles, [h.get_label() for h in handles], frameon=False)

    band(axs[3], 'cum_pipe_L', 'Cumulative pipe outflow', 'tab:red')
    for _, row in samples.iterrows():
        axs[3].axhline(row['volume_to_L'], ls=':', color='grey', lw=0.8)
        if not np.isnan(row['end_min_median']):
            axs[3].annotate(row['sample'], (row['end_min_median'] / 60.0, row['volume_to_L']),
                            textcoords='offset points', xytext=(4, -11), fontsize=9)
    axs[3].set_ylabel('Cumulative outflow (L)')
    axs[3].set_xlabel('Time since start of dosing (h)')
    axs[3].legend(frameon=False, loc='lower right')

    fig.suptitle(f'{design_name.capitalize()} columns, {event_name.replace("_", " ")} event '
                 f'({ev["volume_L"]:.0f} L in {ev["duration_h"]:.0f} h). '
                 f'Line: median; band: 2.5-97.5 percentile', fontsize=10)
    fig.tight_layout()
    path = os.path.join(folder, f'MPiRe_Plants_QUU_{design_name}_{event_name}.png')
    fig.savefig(path, dpi=300)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    return path


def main():
    if not SHOW_PLOTS:
        matplotlib.use('Agg')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(script_dir, OUTPUT_FOLDER)
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(SEED)

    all_summary, all_samples = [], []
    for design_name in DESIGNS:
        for event_name in EVENTS:
            base, baseline, ens = run_ensemble(design_name, event_name, rng)
            summary = summary_table(design_name, event_name, baseline, ens)
            samples = sample_table(design_name, event_name, baseline, ens)
            ts = ensemble_timeseries(ens)

            path = os.path.join(folder, f'MPiRe_Plants_QUU_{design_name}_{event_name}.xlsx')
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                summary.to_excel(writer, sheet_name='Summary', index=False)
                samples.to_excel(writer, sheet_name='Samples', index=False)
                _to_display_units(baseline['series']).to_excel(writer, sheet_name='Baseline', index=False)
                ts.to_excel(writer, sheet_name='MonteCarlo', index=False)
                parameter_table(design_name, base, ens).to_excel(writer, sheet_name='Parameters', index=False)
            plot_case(design_name, event_name, baseline, ts, samples, folder)

            all_summary.append(summary)
            all_samples.append(samples)

            b = baseline['summary']
            print(f"\n{design_name} / {event_name}  (Kf = {base['Kf'] * 3.6e6:.0f} mm/h)")
            print(f"  Monte Carlo runs: {ens['accepted']} accepted, {ens['rejected']} rejected")
            print(f"  start: S = {b['S_start']:.2f}, saturated-zone level = {b['hsz_start_mm']:.0f} mm")
            print(f"  pipe outflow {b['pipe_outflow_L']:.1f} L, overflow {b['overflow_L']:.1f} L, "
                  f"max ponding {b['max_ponding_mm']:.0f} mm, mass balance error {b['mass_balance_error_pct']:.3f}%")
            for _, row in samples.iterrows():
                end = 'not filled' if np.isnan(row['end_min_baseline']) else f"{row['end_min_baseline']:.0f} min"
                print(f"  {row['sample']} ({row['volume_from_L']:.0f}-{row['volume_to_L']:.0f} L) filled at {end}; "
                      f"filled in {row['runs_filled_pct']:.0f}% of accepted runs")

    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    combined = os.path.join(folder, 'MPiRe_Plants_QUU_summary.xlsx')
    with pd.ExcelWriter(combined, engine='openpyxl') as writer:
        pd.concat(all_summary).to_excel(writer, sheet_name='Summary', index=False)
        pd.concat(all_samples).to_excel(writer, sheet_name='Samples', index=False)
        pd.DataFrame({'created': [stamp], 'n_simulations': [N_SIMULATIONS], 'seed': [SEED]}).to_excel(
            writer, sheet_name='Run info', index=False)
    print(f'\nResults saved in {folder}')


if __name__ == '__main__':
    main()
