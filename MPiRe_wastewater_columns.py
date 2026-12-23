"""
Water quantity model for the wastewater columns (Sets 1 and 2)
==============================================================

"""
import os
import time
import datetime
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats


try:
    import cupy as cp
    _cupy_available = True
except ImportError:
    import numpy as cp
    _cupy_available = False


def overflow_consistency_check(df, h_weir_mm, tol_mm=0.1):
    """
    Return True     → run is INVALID   (overflow starts too early)
           False    → run is OK
    """
    invalid_mask = (df['Qover'] > 0) & (df['hp_new'] * 1000 < (h_weir_mm - tol_mm))
    return invalid_mask.any()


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

        if use_gpu and _cupy_available:
            self.xp = cp
            print("Using CuPy for GPU-accelerated array operations.")
        else:
            print("Using NumPy for CPU-based array operations.")
            self.xp = cp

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

    def run_simulation_with_error(self, inflow_series, initial_conditions, dt, total_time,
                                  Kf_range, num_simulations=2000,
                                  parameter_correlations=None, adaptive_timestep=False):

        all_results = []
        all_mass_balance_info = []
        rejected = 0

        start_time = time.time()
        print(f"Running {num_simulations} simulations "
              f"{'with' if adaptive_timestep else 'without'} adaptive timestep.")

        for sim_idx in tqdm(range(num_simulations), desc="Simulations"):
            self.generate_random_parameters(Kf_range, parameter_correlations)
            variable_inflow = [q * float(np.random.uniform(0.90, 1.10))
                               for q in inflow_series]

            results_df, mb_info = self.run_simulation(
                variable_inflow, initial_conditions, dt, total_time,
                adaptive_timestep=adaptive_timestep)

            if overflow_consistency_check(results_df, self.params['hover'] * 1000):
                rejected += 1
                continue

            all_results.append(results_df)
            all_mass_balance_info.append(mb_info)

        elapsed = time.time() - start_time
        print(f"Completed {num_simulations} simulations "
              f"({num_simulations - rejected} accepted, {rejected} rejected) "
              f"in {elapsed:.1f} s")

        if not all_results:
            raise RuntimeError("All simulations failed the overflow-consistency test!")

        concatenated = pd.concat(all_results).groupby(level=0)
        mean_results = concatenated.mean()
        std_results = concatenated.std(ddof=1)

        return mean_results, std_results, all_mass_balance_info

    def generate_random_parameters(self, Kf_range, parameter_correlations=None):
        """
        Generate random parameters with optional correlations.

        Parameters:
        - Kf_range: Tuple (min, max) for hydraulic conductivity
        - parameter_correlations: Dictionary of parameter correlation coefficients
        """
        param_ranges = {
            'Kf': Kf_range,
            'nf': (0.3, 0.45),
            'nsz': (0.3, 0.45),
            'Ss': (0.35, 0.45),
            'Sfc': (0.37, 0.61),
            'b': (10, 14)
        }

        random_params = {}
        for param, (min_val, max_val) in param_ranges.items():
            random_params[param] = np.random.uniform(min_val, max_val)

        if parameter_correlations:
            correlated_params = set()
            for param1, param2, _ in parameter_correlations:
                correlated_params.add(param1)
                correlated_params.add(param2)

            n_params = len(correlated_params)
            if n_params >= 2:
                correlated_param_list = list(correlated_params)
                corr_matrix = np.eye(n_params)

                for param1, param2, corr in parameter_correlations:
                    i = correlated_param_list.index(param1)
                    j = correlated_param_list.index(param2)
                    corr_matrix[i, j] = corr
                    corr_matrix[j, i] = corr

                try:
                    L = np.linalg.cholesky(corr_matrix)
                    z = np.random.standard_normal(n_params)
                    correlated_normals = np.dot(L, z)

                    correlated_uniforms = stats.norm.cdf(correlated_normals)

                    for i, param in enumerate(correlated_param_list):
                        min_val, max_val = param_ranges[param]
                        random_params[param] = min_val + correlated_uniforms[i] * (max_val - min_val)
                except np.linalg.LinAlgError:
                    print("Warning: Could not generate properly correlated parameters. "
                          "Falling back to simplified method.")

        if 'Sfc' in random_params and 'Ss' in random_params:
            random_params['Sfc'] = max(random_params['Sfc'], random_params['Ss'] + 0.1)

        for param, value in random_params.items():
            self.params[param] = value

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

    def save_results_to_excel(self, mean_results, std_results, mass_balance_info, filename, num_simulations=2000):
        """
        Save simulation results to Excel as MPiRe_output.xlsx.

        Parameters:
        - mean_results: DataFrame of mean results
        - std_results: DataFrame of standard deviation results
        - mass_balance_info: Dictionary of mass balance information
        - filename: Not used
        - num_simulations: Number of simulations used to generate results (for CI calculations)
        """
        df = mean_results.copy()

        flow_columns = [
            'Qin', 'Qpf', 'Qover', 'Qinfp', 'Qhc',
            'Qfs', 'Qinfsz', 'Qpipe', 'Qet',
            'Qet_usz', 'Qet_sz', 'Qet_pond'
        ]
        for col in flow_columns:
            if col in df.columns:
                df[col] = df[col] * 1e6

        if 'hp_new' in df.columns:
            df['ponding_volume_mL'] = df['hp_new'] * self.params['Ap'] * 1e6
        if 'hsz_new' in df.columns:
            df['saturated_zone_volume_mL'] = df['hsz_new'] * self.params['nsz'] * self.params['Af'] * 1e6
        if 'S_new' in df.columns:
            nf_for_vol = self.params.get('nf_mean', self.params['nf'])
            df['unsaturated_zone_volume_mL'] = df['S_new'] * nf_for_vol * self.params['Df'] * self.params['Af'] * 1e6

        df = df.reset_index()

        if len(df) > 0:
            df['dt_s'] = df['time'].diff().fillna(df['time'].iloc[0])
        else:
            df['dt_s'] = 0.0

        if all(col in df.columns for col in ['Qpipe']):
            df['total_outflow_mL_s'] = df['Qpipe'].copy()
            if 'Qover' in df.columns:
                df['total_outflow_mL_s'] += df['Qover']
            if 'Qinfp' in df.columns:
                df['total_outflow_mL_s'] += df['Qinfp']
            if 'Qinfsz' in df.columns:
                df['total_outflow_mL_s'] += df['Qinfsz']
            if 'Qet' in df.columns:
                df['total_outflow_mL_s'] += df['Qet']
            if 'Qet_pond' in df.columns:
                df['total_outflow_mL_s'] += df['Qet_pond']

            df['interval_outflow_mL'] = df['total_outflow_mL_s'] * df['dt_s']
            df['cumulative_outflow_mL'] = df['interval_outflow_mL'].cumsum()

            if 'Qin' in df.columns:
                df['interval_inflow_mL'] = df['Qin'] * df['dt_s']
                df['cumulative_inflow_mL'] = df['interval_inflow_mL'].cumsum()

        confidence_level = 0.95
        dof = max(num_simulations - 1, 1)
        t_value = stats.t.ppf((1 + confidence_level) / 2, dof)

        std_idxed = std_results.reset_index(drop=True)
        for column in df.columns:
            if column == 'time':
                continue
            if column in std_results.columns:
                std_series = std_idxed[column].reset_index(drop=True)

                if column in flow_columns:
                    std_series = std_series * 1e6

                if len(std_series) == len(df):
                    margin_of_error = t_value * std_series / (num_simulations ** 0.5)
                    df[f'{column}_lower'] = df[column] - margin_of_error
                    df[f'{column}_upper'] = df[column] + margin_of_error

        script_dir = os.path.dirname(os.path.abspath(__file__))
        final_filename = os.path.join(script_dir, "MPiRe_output.xlsx")

        with pd.ExcelWriter(final_filename, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Simulation Results', index=False)

            mb_df = pd.DataFrame([mass_balance_info])
            mb_df.to_excel(writer, sheet_name='Mass Balance', index=False)

            param_df = pd.DataFrame([self.params])
            param_df.to_excel(writer, sheet_name='Parameters', index=False)

            stats_df = pd.DataFrame([{
                'date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'total_iterations': self.simulation_stats['iterations'],
                'max_mass_balance_error': self.simulation_stats['max_mass_balance_error'],
                'num_simulations': num_simulations
            }])
            stats_df.to_excel(writer, sheet_name='Statistics', index=False)

            if self.simulation_stats['adaptive_timesteps']:
                ats = self.simulation_stats['adaptive_timesteps']
                dt_stats = {
                    'min_dt': min(ats),
                    'max_dt': max(ats),
                    'mean_dt': sum(ats) / len(ats),
                    'median_dt': sorted(ats)[len(ats)//2]
                }
                pd.DataFrame([dt_stats]).to_excel(writer, sheet_name='Timestep Statistics', index=False)

        print(f"Results saved to {final_filename}")


def plot_results_with_error_bars(mean_results, std_results, params, dt, num_simulations=2000):
    """
    Plot simulation results with error bars and statistics as a final static figure.

    Parameters:
    - mean_results: DataFrame of mean results
    - std_results: DataFrame of standard deviation results
    - params: Dictionary of model parameters
    - dt: Base timestep [s]
    - num_simulations: Number of simulations used to generate the results (for CI calculation)
    """
    mean_results = mean_results.reset_index()
    std_results = std_results.reset_index()

    time_hours = mean_results['time'] / 3600.0

    fig, axs = plt.subplots(7, 1, figsize=(12, 24))
    plt.subplots_adjust(hspace=0.5)

    axs[0].set_title("Flow Rates", fontsize=14)
    axs[0].set_ylabel("Flow rate (mL/s)", fontsize=12)
    flow_columns = ['Qin', 'Qpf', 'Qover', 'Qpipe']

    dof = max(num_simulations - 1, 1)
    t_value = stats.t.ppf(0.975, dof)

    for col in flow_columns:
        if col in mean_results.columns:
            y_data = mean_results[col] * 1e6
            if col in std_results.columns:
                err = t_value * std_results[col] * 1e6 / np.sqrt(num_simulations)
            else:
                err = None
            axs[0].errorbar(time_hours, y_data, yerr=err, label=col, capsize=3)
    axs[0].legend()

    axs[1].set_title("Ponding Depth", fontsize=14)
    axs[1].set_ylabel("Ponding depth (mm)", fontsize=12)
    if 'hp_new' in mean_results.columns:
        y_data = mean_results['hp_new'] * 1000.0
        if 'hp_new' in std_results.columns:
            ci = t_value * std_results['hp_new'] * 1000.0 / np.sqrt(num_simulations)
        else:
            ci = np.zeros_like(y_data)
        axs[1].fill_between(time_hours, y_data - ci, y_data + ci, alpha=0.3, label='95% CI')
        axs[1].plot(time_hours, y_data, label="Ponding Depth (Mean)")
        axs[1].axhline(y=params['hover'] * 1000.0, linestyle='--',
                       label=f"Overflow ({params['hover'] * 1000.0:.0f} mm)")
        axs[1].legend()

    axs[2].set_title("Filter Saturation", fontsize=14)
    axs[2].set_ylabel("Filter saturation (-)", fontsize=12)
    if 'S_new' in mean_results.columns:
        y_data = mean_results['S_new']
        if 'S_new' in std_results.columns:
            ci = t_value * std_results['S_new'] / np.sqrt(num_simulations)
        else:
            ci = np.zeros_like(y_data)
        axs[2].fill_between(time_hours, y_data - ci, y_data + ci, alpha=0.3, label='95% CI')
        axs[2].plot(time_hours, y_data, label="Saturation (Mean)")
        axs[2].legend()

    axs[3].set_title("Submerged Zone Depth", fontsize=14)
    axs[3].set_ylabel("Submerged zone depth (mm)", fontsize=12)
    if 'hsz_new' in mean_results.columns:
        y_data = mean_results['hsz_new'] * 1000.0
        if 'hsz_new' in std_results.columns:
            ci = t_value * std_results['hsz_new'] * 1000.0 / np.sqrt(num_simulations)
        else:
            ci = np.zeros_like(y_data)
        axs[3].fill_between(time_hours, y_data - ci, y_data + ci, alpha=0.3, label='95% CI')
        axs[3].plot(time_hours, y_data, label="SZ Depth (Mean)")
        axs[3].legend()

    axs[4].set_title("Evapotranspiration", fontsize=14)
    axs[4].set_ylabel("ET rate (mL/s)", fontsize=12)
    et_columns = ['Qet', 'Qet_usz', 'Qet_sz', 'Qet_pond']
    for col in et_columns:
        if col in mean_results.columns:
            y_data = mean_results[col] * 1e6
            if col in std_results.columns:
                err = t_value * std_results[col] * 1e6 / np.sqrt(num_simulations)
            else:
                err = None
            axs[4].errorbar(time_hours, y_data, yerr=err, label=col, capsize=3)
    axs[4].legend()

    axs[5].set_title("Cumulative Volumes", fontsize=14)
    axs[5].set_ylabel("Cumulative Volume (mL)", fontsize=12)
    dt_series = mean_results['time'].diff().fillna(dt)
    if 'Qin' in mean_results.columns:
        cum_inflow = (mean_results['Qin'] * 1e6 * dt_series).cumsum()
        axs[5].plot(time_hours, cum_inflow, label="Inflow")
    if 'Qpipe' in mean_results.columns:
        total_outflow = mean_results['Qpipe'].copy()
        for col in ['Qover', 'Qinfp', 'Qinfsz', 'Qet', 'Qet_pond']:
            if col in mean_results.columns:
                total_outflow += mean_results[col]
        cum_outflow = (total_outflow * 1e6 * dt_series).cumsum()
        axs[5].plot(time_hours, cum_outflow, label="Outflow")
    if 'Qet' in mean_results.columns:
        cum_et = (mean_results['Qet'] * 1e6 * dt_series).cumsum()
        axs[5].plot(time_hours, cum_et, label="Evapotranspiration")
    axs[5].legend()

    axs[6].set_title("Water Volumes", fontsize=14)
    axs[6].set_ylabel("Water Volume (mL)", fontsize=12)
    axs[6].set_xlabel("Time (hours)", fontsize=12)
    if 'hp_new' in mean_results.columns:
        ponding_vol = mean_results['hp_new'] * params['Ap'] * 1e6
        axs[6].plot(time_hours, ponding_vol, label="Ponding")
    if 'S_new' in mean_results.columns:
        unsat_vol = mean_results['S_new'] * params['nf'] * params['Df'] * params['Af'] * 1e6
        axs[6].plot(time_hours, unsat_vol, label="Unsaturated Zone")
    if 'hsz_new' in mean_results.columns:
        sat_vol = mean_results['hsz_new'] * params['nsz'] * params['Af'] * 1e6
        axs[6].plot(time_hours, sat_vol, label="Saturated Zone")
    axs[6].legend()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_filename = os.path.join(script_dir,
                                 f"MPiRe_water_flow_plot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png")

    plt.tight_layout()
    plt.savefig(plot_filename, dpi=300)
    print(f"Plot saved to {plot_filename}")
    plt.show()


def run_simulation_and_save(model, inflow_series, initial_conditions, dt,
                            total_duration, Kf_range, adaptive_timestep=False):
    """
    Run the simulations and save the results.

    Parameters:
    - model: MPiReQuantityModel instance
    - inflow_series: List of inflow rates [m³/s]
    - initial_conditions: Tuple (hp, S, hsz)
    - dt: Base timestep [s]
    - total_duration: Total simulation time [s]
    - Kf_range: Tuple (min, max) for hydraulic conductivity [m/s]
    - adaptive_timestep: Whether to use adaptive timestepping
    """
    parameter_correlations = [
        ('Kf', 'nf', 0.5),
        ('nf', 'nsz', 0.7)
    ]

    num_simulations = 2000
    print(f"\nRunning simulation with{'' if adaptive_timestep else 'out'} adaptive timestep...")
    mean_results, std_results, all_mb_info = model.run_simulation_with_error(
        inflow_series,
        initial_conditions,
        dt,
        total_duration,
        Kf_range,
        num_simulations=num_simulations,
        parameter_correlations=parameter_correlations,
        adaptive_timestep=adaptive_timestep
    )

    mean_results['ponding_volume_mL'] = mean_results['hp_new'] * model.params['Ap'] * 1e6
    mean_results['saturated_zone_volume_mL'] = (
            mean_results['hsz_new']
            * model.params['Af']
            * model.params['nsz']
            * 1e6
    )

    if 'nf_mean' in model.params:
        mean_results['unsaturated_zone_volume_mL'] = (
                mean_results['S_new']
                * model.params['nf_mean']
                * model.params['Df']
                * model.params['Af']
                * 1e6
        )
    else:
        mean_results['unsaturated_zone_volume_mL'] = (
                mean_results['S_new']
                * model.params['nf']
                * model.params['Df']
                * model.params['Af']
                * 1e6
        )

    plot_results_with_error_bars(mean_results, std_results, model.params, dt, num_simulations)

    print("\nResult Statistics (Mean ± 95% CI, Median):")
    print("-" * 50)
    columns_of_interest = ['hp_new', 'S_new', 'hsz_new', 'Qin', 'Qpipe', 'Qet', 'Qet_pond']

    for column in columns_of_interest:
        if column not in mean_results.columns:
            continue

        max_timestep = mean_results[column].idxmax()

        mean_val = mean_results.loc[max_timestep, column]
        std_val = std_results.loc[max_timestep, column] if column in std_results.columns else 0.0

        median_col = f"median_{column.split('_')[0]}"
        median_val = mean_results.loc[max_timestep, median_col] if median_col in mean_results.columns else mean_val

        dof = max(num_simulations - 1, 1)
        t_val = stats.t.ppf(0.975, dof)

        margin_of_error = t_val * std_val / (num_simulations ** 0.5) if std_val > 0 else 0

        if column in ['hp_new', 'hsz_new']:
            print(
                f"Max {column}: {mean_val * 1000:.2f} ± {margin_of_error * 1000:.2f} mm (median: {median_val * 1000:.2f} mm)")
        elif column == 'S_new':
            print(f"Max {column}: {mean_val:.2f} ± {margin_of_error:.2f} (median: {median_val:.2f})")
        else:
            print(
                f"Max {column}: {mean_val * 1e6:.2f} ± {margin_of_error * 1e6:.2f} mL/s (median: {median_val * 1e6:.2f} mL/s)")

    total_inflow_list = [info['cumulative_inflow'] for info in all_mb_info]
    total_outflow_list = [info['cumulative_outflow'] for info in all_mb_info]
    total_storage_list = [info['storage_change'] for info in all_mb_info]
    mb_error_list = [info['mass_balance_error'] for info in all_mb_info]
    mb_error_percent_list = [info['mass_balance_error_percent'] for info in all_mb_info]

    def mean_and_95ci(data):
        arr = np.array(data)
        m = float(arr.mean())
        s = float(arr.std())
        med = float(np.median(arr))
        n = len(data)
        if n < 2:
            return m, m, m, med
        dof = n - 1
        t_val = stats.t.ppf(0.975, dof)
        margin = t_val * s / (n ** 0.5)
        return m, m - margin, m + margin, med

    print("\nMass Balance Statistics (Mean ± 95% CI, Median):")
    print("-" * 60)
    for name, data_list in [
        ("Total Inflow", total_inflow_list),
        ("Total Outflow", total_outflow_list),
        ("Storage Change", total_storage_list),
        ("Mass Balance Error", mb_error_list),
    ]:
        m, lo, hi, med = mean_and_95ci(data_list)
        print(f"{name}: {m * 1e6:.2f} mL [{lo * 1e6:.2f}, {hi * 1e6:.2f}] (median: {med * 1e6:.2f} mL)")

    m, lo, hi, med = mean_and_95ci(mb_error_percent_list)
    print(f"Mass Balance Error: {m:.4f}% [{lo:.4f}%, {hi:.4f}%] (median: {med:.4f}%)")

    max_error = max(mb_error_percent_list)
    if max_error > 1.0:
        print(f"[WARNING] Maximum mass balance error of {max_error:.4f}% exceeds 1%")

    model.save_results_to_excel(mean_results, std_results, all_mb_info[0], "ignored_filename.xlsx", num_simulations)

    return mean_results, std_results, all_mb_info


if __name__ == "__main__":
    column_diameter = 0.40
    column_area = np.pi * (column_diameter / 2) ** 2

    params = {
        'Kf': 300 / 3600 / 1000,
        'nf': 0.35,
        'nsz': 0.35,
        'Sh': 0.05,
        'Ss': 0.37,
        'Sfc': 0.5,
        'b': 11,

        'Af': column_area,
        'Ap': column_area,
        'Df': 0.85,
        'Dsz': 0.80,
        'hover': 0.05,

        'CQ': 0.61,
        'B': 0.02,
        'g': 9.81,
        'Cr': 0.0,
        'hpipe': 0.80,
        'flagPIPE': 1,
        'lined': True,

        'Ks': 0.0,
        'Cs': 0.0,
        'Psz': 0.0,
        'Pp': 0.0,

        'nf_mean': 0.35,

        'Sw': 0.05,
        'Ss': 0.37,
        'Kc': 1.0,
        'ET0': 0.006
    }

    use_gpu = True
    model = MPiReQuantityModel(params, use_gpu=use_gpu)

    dt = 30.0
    total_duration = 600.0 * 60.0
    inflow_rate = 4.5e-6

    num_steps = int(total_duration / dt)
    inflow_series = []
    for step in range(num_steps):
        current_time = step * dt
        if current_time < 110 * 60:
            inflow = inflow_rate
        else:
            inflow = 0.0
        inflow_series.append(inflow)

    initial_conditions = (0.0, 0.5, 0.80)

    Kf_mean = 300 / 3600 / 1000
    Kf_range = (Kf_mean * 0.5, Kf_mean * 1.5)

    print("\n==== MPiRe water quantity model ====")
    print("1. Run standard simulation (fixed timestep)")
    print("2. Run enhanced simulation (adaptive timestep)")
    print("3. Run parameter sensitivity analysis")
    print("4. Run all three options")
    print("5. Quit")

    while True:
        try:
            choice = int(input("\nEnter your choice (1-5): "))
            if choice in [1, 2, 3, 4, 5]:
                break
            else:
                print("Invalid choice. Please enter a number between 1 and 5.")
        except ValueError:
            print("Please enter a valid number.")

    if choice == 1:
        print("\nRunning standard simulation with fixed timestep...")
        run_simulation_and_save(
            model, inflow_series, initial_conditions, dt,
            total_duration, Kf_range, adaptive_timestep=False
        )

    elif choice == 2:
        print("\nRunning enhanced simulation with adaptive timestep...")
        run_simulation_and_save(
            model, inflow_series, initial_conditions, dt,
            total_duration, Kf_range, adaptive_timestep=True
        )

    elif choice == 3:
        print("\nRunning parameter sensitivity analysis...")
        param_name = input("Enter parameter name to analyze (e.g., Kf, nf, b, Kc): ")
        if param_name in params:
            base_value = params[param_name]
            min_val = float(input(f"Enter minimum value (default: {base_value * 0.5}): ") or base_value * 0.5)
            max_val = float(input(f"Enter maximum value (default: {base_value * 1.5}): ") or base_value * 1.5)
            num_vals = int(input("Enter number of values to test (default: 5): ") or 5)

            param_values = np.linspace(min_val, max_val, num_vals)
            results = model.parameter_sensitivity(
                param_name, param_values, inflow_series,
                initial_conditions, dt, total_duration
            )

            plt.figure(figsize=(10, 6))
            for value, result in results.items():
                max_hp = result['results']['hp_new'].max() * 1000
                plt.plot(value, max_hp, 'o', markersize=8)

            plt.xlabel(f"{param_name} Value")
            plt.ylabel("Maximum Ponding Depth (mm)")
            plt.title(f"Sensitivity of Maximum Ponding Depth to {param_name}")

            script_dir = os.path.dirname(os.path.abspath(__file__))
            plt.savefig(os.path.join(script_dir, f"sensitivity_{param_name}.png"), dpi=300)
            plt.show()
            print(f"Sensitivity plot saved to {os.path.join(script_dir, f'sensitivity_{param_name}.png')}")
        else:
            print(f"Parameter {param_name} not found in model parameters.")

    elif choice == 4:
        print("\n1. Running standard simulation...")
        run_simulation_and_save(
            model, inflow_series, initial_conditions, dt,
            total_duration, Kf_range, adaptive_timestep=False
        )

        print("\n2. Running enhanced simulation...")
        run_simulation_and_save(
            model, inflow_series, initial_conditions, dt,
            total_duration, Kf_range, adaptive_timestep=True
        )

        print("\n3. Running sensitivity analysis for Kf...")
        param_values = np.linspace(Kf_mean * 0.5, Kf_mean * 1.5, 5)
        results = model.parameter_sensitivity(
            'Kf', param_values, inflow_series,
            initial_conditions, dt, total_duration
        )

        plt.figure(figsize=(10, 6))
        for value, result in results.items():
            max_hp = result['results']['hp_new'].max() * 1000
            plt.plot(value, max_hp, 'o', markersize=8)

        plt.xlabel("Kf Value (m/s)")
        plt.ylabel("Maximum Ponding Depth (mm)")
        plt.title("Sensitivity of Maximum Ponding Depth to Kf")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        sensitivity_plot_path = os.path.join(script_dir, "sensitivity_Kf.png")
        plt.savefig(sensitivity_plot_path, dpi=300)
        plt.show()
        print(f"Sensitivity plot saved to {sensitivity_plot_path}")

    elif choice == 5:
        print("Exiting the program.")
