"""Multi-compartment NEURON cell model with an extracellular field (xtra) and background synapses.

NeuronSim_myelin loads a Blue Brain cell (cellChooser*.hoc), applies one or two extracellular fields
(elec_field, elec_field2), adds random excitatory/inhibitory synapses, runs the simulation and records
the membrane potential at the soma, the midpoint of the axon and the midpoint of a dendrite.
get_voltage_metrics() returns spike-train, burst and action-potential metrics and saves the average spike
waveform, phase plots and soma-voltage spectrograms (AllData/, AllPlots/).

Run from the folder that holds the hoc files, cells/ and the compiled mechanisms.
"""

import os
import random
import numpy as np
# np.trapz was renamed np.trapezoid in NumPy 2.0 and later removed; same rule, works on both
_trapezoid = getattr(np, "trapezoid", None) or np.trapz
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram
import plotly  # used by plot_neuron_default()


class NeuronSim_myelin:
    """Creates a read_cell instance; stimulate(), detach() and close() act on it."""

    def __init__(self, human_or_mice=0, cell_id=None, temp=37, dt=0.01,
                 show_morphology_old=False, elec_field=None, elec_field2=None,
                 myelin=False, path="", orientation_idx=None, orientation_vec=None):

        # Orientation metadata (used in filenames/CSV)
        self.orientation_idx = orientation_idx
        self.orientation_vec = orientation_vec

        from neuron import h, gui, rxd  # noqa: F401
        from neuron.units import ms, mV  # noqa: F401

        # Load HOC files
        h.load_file("stdrun.hoc")
        h.load_file("nrngui.hoc")
        h.load_file("import3d.hoc")
        h.load_file("interpCoordinates.hoc")
        h.load_file("setPointers.hoc")
        if myelin:
            h.load_file("cellChooser_myelin.hoc")
        else:
            h.load_file("cellChooser_non.hoc")
        h.load_file("setParams.hoc")
        if myelin:
            h.load_file("editMorphology_myelin.hoc")
        else:
            h.load_file("editMorphology_non.hoc")
        if show_morphology_old:
            h.load_file("calcVe.hoc")
            h.load_file('color_max.hoc')
            h('color_plotmax()')

        # Save paths
        self.save_path = path
        self.save_path_plots = path

        class read_cell:
            """NEURON cell, synapses and stimulation vectors."""

            def __init__(self, human_or_mice=0, cell_id=None, temp=37, dt=0.01,
                         show_morphology_old=False, myelin=False,
                         orientation_idx=None, orientation_vec=None):
                self._cwd = os.getcwd()
                self.save_path = os.path.join(self._cwd)
                self.save_path_plots = path
                os.makedirs(self.save_path, exist_ok=True)
                from neuron import h
                from neuron.units import ms, mV  # noqa: F401

                # Holder attributes for resources we need to detach/clean
                self._t_vec_ss = None
                self._stim_waveform_ss = None
                self._t_vec_ss_2 = None
                self._stim_waveform_ss_2 = None

                self._t_vec = None
                self._stim_waveform = None
                self._t_vec_2 = None
                self._stim_waveform_2 = None

                # Recording vectors (soma + mid-axon + mid-dendrite + time)
                self._soma_recording_vec = None
                self._axon_mid_recording_vec = None  # midpoint axon
                self._dend_mid_recording_vec = None  # midpoint dend (on lineage)
                self._t_record_vec = None

                self._soma_name = None
                self._axon_mid_name = None
                self._dend_mid_name = None

                # Axon metadata
                self._axon_mid_loc = None
                self._axon_mid_path_um = None
                # Dendrite metadata
                self._dend_mid_loc = None
                self._dend_mid_path_um = None

                # Synapse / NetStim / NetCon collections
                self.exc_synapses, self.exc_stims, self.exc_netcons = [], [], []
                self.inh_synapses, self.inh_stims, self.inh_netcons = [], [], []

                # Metadata
                self.human_or_mice = human_or_mice
                self.orientation_idx = orientation_idx
                self.orientation_vec = orientation_vec
                self.myelin = myelin

                from neuron import h
                if self.human_or_mice == 0:
                    h('setParamsAdultHuman()')
                else:
                    h('setParamsAdultRat()')

                self.cell_dict = [
                    "L1_NGC-DA_bNAC219_1", "L1_NGC-DA_bNAC219_2", "L1_NGC-DA_bNAC219_3", "L1_NGC-DA_bNAC219_4", "L1_NGC-DA_bNAC219_5",
                    "L23_PC_cADpyr229_1", "L23_PC_cADpyr229_2", "L23_PC_cADpyr229_3", "L23_PC_cADpyr229_4", "L23_PC_cADpyr229_5",
                    "L4_LBC_cACint209_1", "L4_LBC_cACint209_2", "L4_LBC_cACint209_3", "L4_LBC_cACint209_4", "L4_LBC_cACint209_5",
                    "L5_TTPC2_cADpyr232_1", "L5_TTPC2_cADpyr232_2", "L5_TTPC2_cADpyr232_3", "L5_TTPC2_cADpyr232_4", "L5_TTPC2_cADpyr232_5",
                    "L6_TPC_L4_cADpyr231_1", "L6_TPC_L4_cADpyr231_2", "L6_TPC_L4_cADpyr231_3", "L6_TPC_L4_cADpyr231_4", "L6_TPC_L4_cADpyr231_5",
                    "L23_ChC_cACint209_1", "L23_ChC_cACint209_2", "L23_ChC_cACint209_3", "L23_ChC_cACint209_4", "L23_ChC_cACint209_5",
                    "L23_LBC_bNAC219_1", "L23_LBC_cNAC187_1", "L23_LBC_cNAC187_2", "L23_LBC_cNAC187_3", "L23_LBC_cNAC187_4", "L23_LBC_cNAC187_5",
                    "L5_TTPC1_cADpyr232_1", "L5_TTPC1_cADpyr232_2", "L5_TTPC1_cADpyr232_3", "L5_TTPC1_cADpyr232_4", "L5_TTPC1_cADpyr232_5"
                ]
                self.orientation_idx = orientation_idx
                self.orientation_vec = orientation_vec

                if cell_id is None:
                    for i in range(len(self.cell_dict)):
                        print(f"Choose cell id {i+1} for the cell model {self.cell_dict[i]}")
                    cell_id = int(input("Input the desired cell id:"))
                self.cell_id = cell_id

                h(f'cell_chooser({str(cell_id)})')
                h.celsius = temp
                h.dt = dt

                
                print("Temparature chosen for simulation:", h.celsius)
                print(f"Discretization Step for simulation: {h.dt} ms")

            # Dendrite / Axon selection helpers
            def _is_dendritic(self, sec):
                """Heuristic: treat typical dendritic section names as dendrites."""
                nm = sec.name().lower()
                return any(k in nm for k in ("dend", "apic", "basal", "tuft", "oblique"))

            def _is_axonal(self, sec):
                """Heuristic: treat typical axonal section names as axon."""
                nm = sec.name().lower()
                return any(k in nm for k in ("axon", "node", "myelin", "paranode", "internode", "hillock", "ais"))

            def _get_soma_section(self):
                from neuron import h
                soma_secs = [sec for sec in h.allsec() if "soma" in sec.name().lower()]
                return soma_secs[0] if soma_secs else list(h.allsec())[0]

            def _find_farthest_dend_loc(self, metric="path"):
                """
                Return (section, loc, distance_um) for the farthest dendritic point from the soma.
                metric: 'path' (cable distance) or 'euclidean'.
                """
                from neuron import h
                try:
                    h.define_shape()
                except Exception:
                    pass
                soma_sec = self._get_soma_section()
                dend_secs = [sec for sec in h.allsec() if self._is_dendritic(sec)]
                if not dend_secs:
                    return None, None, None

                far_sec, far_x, far_d = None, 0.5, -1.0
                if metric == "path":
                    # Set soma(0.5) as distance origin; distance() returns path length in µm
                    h.distance(0, soma_sec(0.5))
                    for sec in dend_secs:
                        for seg in sec:
                            d = h.distance(seg.x, sec=sec)
                            if d > far_d:
                                far_d, far_sec, far_x = d, sec, seg.x
                elif metric == "euclidean":
                    h.distance(0, soma_sec(0.5))
                    for sec in dend_secs:
                        for seg in sec:
                            d = h.distance(seg.x, sec=sec)
                            if d > far_d:
                                far_d, far_sec, far_x = d, sec, seg.x
                else:
                    raise ValueError("metric must be 'path' or 'euclidean'")
                return far_sec, far_x, far_d

            def _get_lineage_to_soma(self, start_sec, soma_sec=None):
                """
                Return an ordered list of sections from start_sec up to (and including) soma_sec.
                Uses SectionRef().parent to walk the morphology tree upwards.
                """
                from neuron import h
                if soma_sec is None:
                    soma_sec = self._get_soma_section()
                lineage = []
                sec = start_sec
                seen = set()
                while sec is not None:
                    lineage.append(sec)
                    key = sec.name()
                    if key in seen:
                        break
                    seen.add(key)
                    sr = h.SectionRef(sec=sec)
                    if hasattr(sr, "has_parent") and sr.has_parent():
                        parent = sr.parent
                        if parent is None:
                            break
                        if parent == soma_sec:
                            lineage.append(parent)
                            break
                        sec = parent
                    else:
                        break
                return lineage

            def _find_midpoint_on_lineage(self, far_sec, far_x, far_dist_um, soma_sec=None):
                """
                Along the lineage (soma -> far_sec), find (sec, x, dist_um) whose path distance
                from soma is closest to far_dist_um/2.
                """
                from neuron import h
                try:
                    h.define_shape()
                except Exception:
                    pass
                if soma_sec is None:
                    soma_sec = self._get_soma_section()
                h.distance(0, soma_sec(0.5))
                target = 0.5 * float(far_dist_um)
                lineage = self._get_lineage_to_soma(far_sec, soma_sec=soma_sec)

                best = (None, None, None)
                best_err = float("inf")
                for sec in lineage:
                    for seg in sec:
                        d = h.distance(seg.x, sec=sec)
                        err = abs(d - target)
                        if err < best_err:
                            best = (sec, seg.x, d)
                            best_err = err
                return best  # (sec, x, dist_um)

            def _find_midpoint_axon(self):
                """
                Find the midpoint of the axon by path distance from the soma.
                Returns (section, loc, distance_um) for the axon segment closest to
                half the total axon path length, or (None, None, None) if no axon found.
                """
                from neuron import h
                try:
                    h.define_shape()
                except Exception:
                    pass
                soma_sec = self._get_soma_section()
                axon_secs = [sec for sec in h.allsec() if self._is_axonal(sec)]
                if not axon_secs:
                    return None, None, None

                h.distance(0, soma_sec(0.5))

                # Find the farthest axon point (total axon extent)
                far_d = -1.0
                for sec in axon_secs:
                    for seg in sec:
                        d = h.distance(seg.x, sec=sec)
                        if d > far_d:
                            far_d = d

                if far_d <= 0:
                    return None, None, None

                target = 0.5 * far_d
                best_sec, best_x, best_d = None, None, None
                best_err = float("inf")
                for sec in axon_secs:
                    for seg in sec:
                        d = h.distance(seg.x, sec=sec)
                        err = abs(d - target)
                        if err < best_err:
                            best_sec, best_x, best_d = sec, seg.x, d
                            best_err = err
                return best_sec, best_x, best_d  # (sec, x, dist_um)
            def add_random_synapses(self,
                                    n_exc=500,
                                    n_inh=100,
                                    freq_exc=10,
                                    freq_inh=10,
                                    weight_exc=0.001,
                                    weight_inh=0.002,
                                    seed=None):
                from neuron import h
                if seed is not None:
                    random.seed(seed)
                sections = list(h.allsec())
                if not sections:
                    raise RuntimeError("No sections found. Did you call cell_chooser(cell_id)?")

                # Reset lists to avoid accumulation
                self.exc_synapses, self.exc_stims, self.exc_netcons = [], [], []
                self.inh_synapses, self.inh_stims, self.inh_netcons = [], [], []

                soma_secs = [sec for sec in sections if "soma" in sec.name()]
                dend_secs = [sec for sec in sections if self._is_dendritic(sec)]
                if not soma_secs:
                    soma_secs = [sections[0]]

                # Excitatory
                for i in range(n_exc):
                    if dend_secs and random.random() < 0.9:
                        sec = random.choice(dend_secs)
                        loc = random.random()
                    else:
                        sec = random.choice(soma_secs)
                        loc = 0.5

                    syn = h.Exp2Syn(sec(loc))
                    #syn.tau = 2.0
                    syn.e = 0
                    syn.tau1 = 0.5
                    syn.tau2 = 8.0
                    stim = h.NetStim()
                    stim.interval = 1000.0 / max(freq_exc, 1e-6)
                    stim.number = 1e9
                    stim.start = random.uniform(0, 20)
                    stim.noise = 1
                    if seed is not None:
                        stim.seed(seed + i)

                    nc = h.NetCon(stim, syn)
                    nc.delay = 0.01
                    nc.weight[0] = weight_exc

                    self.exc_synapses.append(syn)
                    self.exc_stims.append(stim)
                    self.exc_netcons.append(nc)

                # Inhibitory
                #sec = soma_secs[0]
                for j in range(n_inh):
                    if dend_secs and random.random() < 0.9:
                        sec = random.choice(dend_secs)
                        loc = random.random()
                    else:
                        sec = random.choice(soma_secs)
                        loc = 0.5

                    syn = h.Exp2Syn(sec(loc))
                    #syn.tau = 2.0
                    #syn = h.Exp2Syn(sec(0.5))
                    syn.e = -75
                    syn.tau1 = 0.5
                    syn.tau2 = 8.0

                    stim = h.NetStim()
                    stim.interval = 1000.0 / max(freq_inh, 1e-6)
                    stim.number = 1e9
                    stim.start = random.uniform(0, 20)
                    stim.noise = 1
                    if seed is not None:
                        stim.seed(seed + 1000 + j)

                    nc = h.NetCon(stim, syn)
                    nc.delay = random.uniform(0.1, 2.0)
                    nc.weight[0] = weight_inh

                    self.inh_synapses.append(syn)
                    self.inh_stims.append(stim)
                    self.inh_netcons.append(nc)

                return (self.exc_synapses, self.exc_stims, self.exc_netcons,
                        self.inh_synapses, self.inh_stims, self.inh_netcons)

            # Metrics / plots / transforms
            def get_voltage_metrics(
                self,
                threshold=0,            # mV peak height threshold for find_peaks
                prominence=40,            # mV prominence for find_peaks
                baseline_window=200,      # ms used to compute v_rest
                burst_isi_threshold=20,   # ms to group spikes into bursts
                avg_window_pre_ms=3.0,    # ms before the spike peak to include in averaging
                avg_window_post_ms=6.0,   # ms after the spike peak to include in averaging
                save_waveform_artifacts=True,
                save_phase_hist=True,
                save_spectrogram=True,
                phase_hist_bins=(120, 120),   # (bins_V, bins_dVdt)
                phase_hist_v_range=None,      # e.g., (-90, 60)
                phase_hist_dv_range=None,     # e.g., (-400, 400) mV/ms
                spec_window_ms=200.0,         # spectrogram window (ms)
                spec_overlap=0.5              # fraction overlap between windows
            ):
                """
                Spike-train metrics and the average spike waveform and phase plot over all spikes
                with a full pre/post window. AP threshold, amplitude, half-width and AHP are medians
                over spikes. Also saves a V vs dV/dt density histogram, spectrograms (up to 100 Hz
                and 4000 Hz), the mean PSD and band powers (0-4, 5-8, 9-12, 13-18, 19-35 Hz).
                """
                import numpy as np
                import pandas as pd
                import matplotlib.pyplot as plt

                v = np.array(self.soma_recording)
                t = np.array(self.t)

                # Spike detection (height + prominence)
                peaks, _ = find_peaks(v, height=threshold, prominence=prominence)
                spike_times = t[peaks]
                spike_mask = spike_times >= 100.0
                spike_times = spike_times[spike_mask]
                peaks = peaks[spike_mask]
                n_spikes = len(peaks)
                t_start = 100.0
                t_end = t[-1]
                duration = max(t_end - t_start, 1.0)

                firing_rate = n_spikes / (duration / 1000.0)

                isi = np.diff(spike_times)
                cv_isi = np.std(isi) / np.mean(isi) if len(isi) > 1 else np.nan

                # Baseline/rest voltage from early window
                baseline_idx = t < (t[0] + baseline_window)
                v_rest = np.mean(v[baseline_idx]) if np.any(baseline_idx) else np.mean(v)

                # Bursting
                bursts = []
                if n_spikes > 1:
                    current_burst = [spike_times[0]]
                    for i, dt_ in enumerate(isi):
                        if dt_ <= burst_isi_threshold:
                            current_burst.append(spike_times[i + 1])
                        else:
                            if len(current_burst) > 1:
                                bursts.append(current_burst)
                            current_burst = [spike_times[i + 1]]
                    if len(current_burst) > 1:
                        bursts.append(current_burst)

                burst_sizes = [len(b) for b in bursts]
                burst_durations = [b[-1] - b[0] for b in bursts]
                n_bursts = len(bursts)
                burst_fraction = (sum(burst_sizes) / n_spikes) if n_spikes > 0 else np.nan

                # Averaged spike waveform & phase
                if len(t) > 1:
                    dt_ms = float(np.median(np.diff(t)))
                else:
                    dt_ms = 0.1  # fallback

                n_pre = int(round(avg_window_pre_ms / max(dt_ms, 1e-12)))
                n_post = int(round(avg_window_post_ms / max(dt_ms, 1e-12)))
                win_len = n_pre + n_post + 1

                # Time-aware derivative dV/dt (mV/ms)
                dv_full = np.gradient(v, t) if len(t) > 1 else np.zeros_like(v)
                # Helper functions for multi-AP metrics (inside get_voltage_metrics)

                def _first_threshold_index(i_peak, v, dv, search_back=5.0, t=None, dv_abs=10.0, frac=0.05):
                    """
                    Find threshold index before a peak:
                    - search_back: ms window to look back from peak.
                    - dv_abs: absolute dV/dt threshold (mV/ms).
                    - frac: relative threshold as a fraction of the max upstroke dV/dt leading to the peak.
                    Returns index of threshold or None.
                    """
                    if t is None or len(t) < 2:
                        return None
                    dt_ms = float(np.median(np.diff(t)))
                    n_back = int(round(search_back / max(dt_ms, 1e-12)))
                    i0 = max(1, i_peak - n_back)  # avoid index 0 for dv access
                    # max upstroke before the peak
                    dv_pre = dv[i0:i_peak+1]
                    if dv_pre.size == 0 or not np.isfinite(dv_pre).any():
                        return None
                    dv_max = np.nanmax(dv_pre)
                    dv_rel = frac * dv_max
                    dv_thr = max(dv_abs, dv_rel)
                    # scan forward from i0 to i_peak: first time dv exceeds dv_thr
                    for k in range(i0, i_peak+1):
                        if np.isfinite(dv[k]) and dv[k] >= dv_thr:
                            return k
                    return None
                
                def _half_width(i_peak, v, t, v_th):
                    """
                    Compute half-width for a single AP using linear interpolation around V_half.
                    Returns width_ms or np.nan if crossings not found.
                    """
                    v_pk = v[i_peak]
                    v_half = v_th + 0.5*(v_pk - v_th)
                    # rising crossing: search backward from peak to threshold level
                    i_rise = None
                    for k in range(i_peak-1, -1, -1):
                        if v[k] <= v_half <= v[k+1]:
                            # linear interp time
                            frac = (v_half - v[k]) / (v[k+1] - v[k] + 1e-12)
                            t_rise = t[k] + frac*(t[k+1] - t[k])
                            i_rise = t_rise
                            break
                    # falling crossing: search forward from peak
                    i_fall = None
                    for k in range(i_peak, len(v)-1):
                        if v[k+1] <= v_half <= v[k]:
                            frac = (v_half - v[k]) / (v[k+1] - v[k] + 1e-12)
                            t_fall = t[k] + frac*(t[k+1] - t[k])
                            i_fall = t_fall
                            break
                    if i_rise is None or i_fall is None:
                        return np.nan
                    return float(i_fall - i_rise)
                
                def _ahp_amplitude(i_peak, v, t, v_th, window_ms=20.0):
                    """
                    AHP amplitude measured as V_th - min(V) within [t_peak, t_peak+window_ms].
                    Positive values mean a hyperpolarizing dip.
                    """
                    t_peak = t[i_peak]
                    t_end = t_peak + window_ms
                    # indices within window
                    j0 = i_peak
                    j1 = j0
                    while j1 < len(t) and t[j1] <= t_end:
                        j1 += 1
                    if j1 <= j0+1:
                        return np.nan
                    v_min_after = np.nanmin(v[j0:j1])
                    return float(v_th - v_min_after)

                segments = []
                segments_dv = []
                for p in peaks:
                    if p - n_pre >= 0 and p + n_post < len(v):
                        seg_v = v[p - n_pre: p + n_post + 1]
                        seg_dv = dv_full[p - n_pre: p + n_post + 1]
                        if len(seg_v) == win_len and len(seg_dv) == win_len:
                            segments.append(seg_v)
                            segments_dv.append(seg_dv)

                segments = np.array(segments) if len(segments) else np.empty((0, win_len))
                segments_dv = np.array(segments_dv) if len(segments_dv) else np.empty((0, win_len))
                n_used = int(segments.shape[0])
                t_rel = (np.arange(-n_pre, n_post + 1) * dt_ms).astype(float)
                # Multi-AP feature extraction
                ap_thr_list, ap_amp_list, ap_hw_list, ap_ahp_list = [], [], [], []
                if len(peaks) > 0 and len(t) > 1:
                    for p in peaks:
                        # require a small pre/post margin around the peak
                        thr_idx = _first_threshold_index(p, v, dv_full, search_back=5.0, t=t, dv_abs=10.0, frac=0.05)
                        if thr_idx is None or thr_idx >= p:
                            continue
                        V_th = float(v[thr_idx])
                        A_amp = float(v[p] - V_th)
                        W_hw  = _half_width(p, v, t, V_th)
                        A_ahp = _ahp_amplitude(p, v, t, V_th, window_ms=20.0)
                
                        # sanity checks: discard pathological values
                        if not np.isfinite(A_amp) or A_amp <= 5.0:
                            continue
                        if not np.isfinite(W_hw) or W_hw <= 0.05 or W_hw > 5e2:  # in ms
                            W_hw = np.nan
                        if not np.isfinite(A_ahp):
                            A_ahp = np.nan
                
                        ap_thr_list.append(V_th)
                        ap_amp_list.append(A_amp)
                        ap_hw_list.append(W_hw)
                        ap_ahp_list.append(A_ahp)
                
                # medians and IQRs
                def _robust_agg(arr):
                    arr = np.array([x for x in arr if np.isfinite(x)], dtype=float)
                    if arr.size == 0:
                        return np.nan, np.nan, 0
                    med = float(np.median(arr))
                    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
                    return med, iqr, int(arr.size)
                
                ap_thr_med, ap_thr_iqr, n_thr = _robust_agg(ap_thr_list)
                ap_amp_med, ap_amp_iqr, n_amp = _robust_agg(ap_amp_list)
                ap_hw_med,  ap_hw_iqr,  n_hw  = _robust_agg(ap_hw_list)
                ap_ahp_med, ap_ahp_iqr, n_ahp = _robust_agg(ap_ahp_list)

                if n_used > 0:
                    mean_wave = segments.mean(axis=0)
                    std_wave = segments.std(axis=0)
                    mean_dv = segments_dv.mean(axis=0)
                    std_dv = segments_dv.std(axis=0)
                else:
                    mean_wave = np.full(win_len, np.nan)
                    std_wave = np.full(win_len, np.nan)
                    mean_dv = np.full(win_len, np.nan)
                    std_dv = np.full(win_len, np.nan)

                # Output directory (per orientation)
                orientation_tag = f"orient{self.orientation_idx}" if self.orientation_idx is not None else "orientNA"
                out_dir = os.path.join(self.save_path_plots, "AllData", f"data_{orientation_tag}")
                os.makedirs(out_dir, exist_ok=True)

                base_tag = f"cell{self.cell_id}_avgwin_pre{avg_window_pre_ms:.2f}ms_post{avg_window_post_ms:.2f}ms"

                # Save averaged waveform & phase CSV/PNGs
                if save_waveform_artifacts:
                    # CSV: average spike waveform
                    wf_csv = os.path.join(out_dir, f"{base_tag}_spike_avg_waveform.csv")
                    pd.DataFrame({
                        "t_rel_ms": t_rel,
                        "mean_mV": mean_wave,
                        "std_mV": std_wave,
                        "n_spikes_used": [n_used] + [np.nan] * (len(t_rel) - 1)
                    }).to_csv(wf_csv, index=False)

                    # CSV: average phase trajectory
                    ph_csv = os.path.join(out_dir, f"{base_tag}_phase_avg.csv")
                    pd.DataFrame({
                        "t_rel_ms": t_rel,
                        "V_mean_mV": mean_wave,
                        "dVdt_mean_mV_per_ms": mean_dv,
                        "V_std_mV": std_wave,
                        "dVdt_std_mV_per_ms": std_dv,
                        "n_spikes_used": [n_used] + [np.nan] * (len(t_rel) - 1)
                    }).to_csv(ph_csv, index=False)

                    # Plot: averaged spike waveform (mean ± std)
                    plt.figure(figsize=(8, 4))
                    plt.plot(t_rel, mean_wave, label="Mean waveform", color="#1f77b4", lw=2)
                    if n_used > 0 and np.isfinite(std_wave).any():
                        plt.fill_between(t_rel, mean_wave - std_wave, mean_wave + std_wave,
                                         color="#1f77b4", alpha=0.2, label="±1 SD")
                    plt.axvline(0, color="k", lw=0.8, alpha=0.6)
                    plt.title(f"Average Spike Waveform (n={n_used})")
                    plt.xlabel("Time relative to peak (ms)")
                    plt.ylabel("Voltage (mV)")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"{base_tag}_spike_avg_waveform.png"))
                    plt.close()

                    # Plot: averaged phase trajectory (V vs dV/dt)
                    plt.figure(figsize=(5, 5))
                    plt.plot(mean_wave, mean_dv, color="#d62728", lw=2, label="Mean phase")
                    plt.title(f"Average Phase Plot (n={n_used})")
                    plt.xlabel("V (mV)")
                    plt.ylabel("dV/dt (mV/ms)")
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"{base_tag}_phase_avg.png"))
                    plt.close()

                # Phase-density histogram
                if save_phase_hist and len(v) > 2:
                    # dV/dt over full trace (mV/ms)
                    dv_full = np.gradient(v, t) if len(t) > 1 else np.zeros_like(v)
                    V = v
                    dV = dv_full

                    # ranges
                    vmin, vmax = np.nanmin(V), np.nanmax(V)
                    dvmin, dvmax = np.nanpercentile(dV, 0.5), np.nanpercentile(dV, 99.5)

                    plt.figure(figsize=(6, 5))
                    plt.hist2d(V, dV, bins=phase_hist_bins, range=[[vmin, vmax], [dvmin, dvmax]],
                               cmap="viridis")
                    plt.colorbar(label="Counts")
                    plt.title("Phase-density histogram")
                    plt.xlabel("V (mV)")
                    plt.ylabel("dV/dt (mV/ms)")
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"cell{self.cell_id}_phase_hist2d.png"))
                    plt.close()

                # Spectrograms (soma voltage)
                spec_summary = None
                if save_spectrogram and len(t) > 2:
                    # Sampling rate in Hz (t in ms)
                    dt_ms = float(np.median(np.diff(t)))
                    fs_Hz = 1000.0 / max(dt_ms, 1e-12)

                    nperseg = max(64, int(round(spec_window_ms * 1e-3 * fs_Hz)))
                    noverlap = int(round(spec_overlap * nperseg))

                    f, t_spec, Sxx = spectrogram(
                        v, fs=fs_Hz, nperseg=nperseg, noverlap=noverlap,
                        scaling='density', mode='psd'
                    )
                    # Sxx: [freq, time], units ~ mV^2/Hz ; f in Hz, t_spec in seconds

                    # spectrograms up to 100 Hz and 4000 Hz
                    for fmax, tag in [(100.0, "max100Hz"), (4000.0, "max4000Hz")]:
                        idx = f <= fmax
                        f_plot = f[idx]
                        S_plot = Sxx[idx, :]

                        plt.figure(figsize=(8, 4))
                        t_spec_ms = t_spec * 1000.0
                        plt.pcolormesh(
                            t_spec_ms, f_plot, 10*np.log10(S_plot + 1e-20),
                            shading='gouraud', cmap="magma"
                        )
                        plt.ylabel('Frequency (Hz)')
                        plt.xlabel('Time (ms)')
                        plt.title(f"Spectrogram (soma V) – ≤ {int(fmax)} Hz")
                        cbar = plt.colorbar()
                        cbar.set_label('Power (dB)')
                        plt.tight_layout()
                        plt.savefig(os.path.join(out_dir, f"cell{self.cell_id}_spectrogram_{tag}.png"))
                        plt.close()

                    # Mean spectrum (average PSD over time)
                    mean_spectrum = np.mean(Sxx, axis=1)

                    # full mean PSD
                    spec_csv = os.path.join(out_dir, f"cell{self.cell_id}_spectrogram_mean_psd.csv")
                    pd.DataFrame({
                        "freq_Hz": f,
                        "mean_psd_mV2_per_Hz": mean_spectrum
                    }).to_csv(spec_csv, index=False)

                    # Band powers
                    custom_bands = [(0, 4), (5, 8), (9, 12), (13, 18), (19, 35)]
                    band_rows = []
                    for lo, hi in custom_bands:
                        mask = (f >= lo) & (f < hi)
                        band_power = float(_trapezoid(mean_spectrum[mask], f[mask])) if np.any(mask) else 0.0
                        band_rows.append({"band_Hz": f"{lo}-{hi}", "power_mV2": band_power})

                    bands_csv = os.path.join(out_dir, f"cell{self.cell_id}_spectrogram_bandpowers_custom.csv")
                    pd.DataFrame(band_rows).to_csv(bands_csv, index=False)

                    spec_summary = {
                        "sampling_rate_Hz": fs_Hz,
                        "window_nperseg": nperseg,
                        "overlap_n": noverlap,
                        "mean_psd_csv": spec_csv,
                        "bandpowers_csv": bands_csv,
                        "spectrogram_pngs": [
                            f"cell{self.cell_id}_spectrogram_max100Hz.png",
                            f"cell{self.cell_id}_spectrogram_max4000Hz.png"
                        ]
                    }

                # Return metrics dict
                metrics = {
                    # spike-train metrics
                    "n_spikes": n_spikes,
                    "spike_times_ms": spike_times,
                    "firing_rate_Hz": firing_rate,
                    "isi_ms": isi,
                    "cv_isi": cv_isi,
                    "v_rest_mV": v_rest,

                    "n_bursts": n_bursts,
                    "burst_sizes": burst_sizes,
                    "burst_durations_ms": burst_durations,
                    "burst_fraction": burst_fraction,

                    # Averaged spike waveform & phase content (compact)
                    "spike_avg": {
                        "align": "peak",
                        "window_pre_ms": float(avg_window_pre_ms),
                        "window_post_ms": float(avg_window_post_ms),
                        "t_rel_ms": t_rel,
                        "mean_mV": mean_wave,
                        "std_mV": std_wave,
                        "n_spikes_used": n_used
                    },
                    "phase_avg": {
                        "align": "peak",
                        "t_rel_ms": t_rel,
                        "V_mean_mV": mean_wave,
                        "V_std_mV": std_wave,
                        "dVdt_mean_mV_per_ms": mean_dv,
                        "dVdt_std_mV_per_ms": std_dv,
                        "n_spikes_used": n_used
                    },
                    # Spectrogram summary (paths & params), if computed
                    "spectrogram": spec_summary
                }

                # Orientation metadata
                metrics["orientation_idx"] = getattr(self, "orientation_idx", None)
                metrics["orientation_vec"] = getattr(self, "orientation_vec", None)
                # Vm statistics
                metrics["vm_mean_mV"] = float(np.nanmean(v)) if v.size else np.nan
                metrics["vm_std_mV"]  = float(np.nanstd(v))  if v.size else np.nan
                
                # Multi-AP aggregates (median; also include IQRs and counts)
                metrics["ap_threshold_mV"]    = ap_thr_med
                metrics["ap_threshold_IQR"]   = ap_thr_iqr
                metrics["ap_threshold_n"]     = n_thr
                
                metrics["ap_amplitude_mV"]    = ap_amp_med
                metrics["ap_amplitude_IQR"]   = ap_amp_iqr
                metrics["ap_amplitude_n"]     = n_amp
                
                metrics["ap_halfwidth_ms"]    = ap_hw_med
                metrics["ap_halfwidth_IQR"]   = ap_hw_iqr
                metrics["ap_halfwidth_n"]     = n_hw
                
                metrics["ahp_amplitude_mV"]   = ap_ahp_med
                metrics["ahp_amplitude_IQR"]  = ap_ahp_iqr
                metrics["ahp_amplitude_n"]    = n_ahp

                return metrics

            def plot_neuron_default(self):
                from neuron import h
                ps = h.PlotShape(False)
                ps.plot(plotly).show()

            def _get_reference_loc(self):
                from neuron import h
                coord_3d_main_axon = []
                for sec in h.main_ax_list:
                    coord_3d_main_axon.append([sec(0.5).xtra.x, sec(0.5).xtra.y, sec(0.5).xtra.z])
                coord_3d_main_axon = np.array(coord_3d_main_axon)
                uu, dd, vv = np.linalg.svd(coord_3d_main_axon - np.mean(coord_3d_main_axon, axis=0))
                axon_dir = vv[0] / np.sqrt(np.sum(vv[0] ** 2))
                axon_dir_sph = self._cart_to_sph(axon_dir)

                soma = list(h.allsec())[0]
                soma_loc = np.array([soma(0.5).xtra.x, soma(0.5).xtra.y, soma(0.5).xtra.z])

                print(f"The reference position being used to orient neuron is x: {round(soma_loc[0],3)} um, y: {round(soma_loc[1],3)} um, z {round(soma_loc[2],3)} um")
                print(f"The roughly linear direction of the main axon is the unit direction : "
                      f"[{round(axon_dir[0],3)}, {round(axon_dir[1],3)}, {round(axon_dir[2],3)}] ")
                return axon_dir.flatten(), axon_dir_sph.flatten(), soma_loc.flatten(), coord_3d_main_axon

            def _cart_to_sph(self, pos):
                if len(pos.shape) == 1:
                    pos = pos.reshape(1, -1)
                r = np.sqrt(np.sum(pos ** 2, axis=1)).reshape(1, -1)
                theta = np.arccos(pos[:, 2] / r).reshape(1, -1)
                phi = np.arctan2(pos[:, 1], pos[:, 0]).reshape(1, -1)
                sph_pos = np.hstack([r, theta, phi])
                return sph_pos

            def _sph_to_cart(self, pos):
                if len(pos.shape) == 1:
                    pos = pos.reshape(1, -1)
                x = pos[:, 0] * np.sin(pos[:, 1]) * np.cos(pos[:, 2])
                y = pos[:, 0] * np.sin(pos[:, 1]) * np.sin(pos[:, 2])
                z = pos[:, 0] * np.cos(pos[:, 1])
                cart_pos = np.hstack([x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)])
                return cart_pos

            def _translate_rotate_neuron(self, pos_neuron=np.array([0, 0, 0]), angle=np.array([0, 0]), plot=False):
                from neuron import h
                axon_dir, axon_sph_dir, soma_loc, main_axon_coord = self._get_reference_loc()
                current_theta, current_phi = axon_sph_dir[1], axon_sph_dir[2]
                sec_xyz_tr = []
                sec_lst = []
                for sec in h.allsec():
                    seg_xyz_tr = []
                    for seg in sec:
                        x, y, z = seg.xtra.x, seg.xtra.y, seg.xtra.z
                        # Translate soma to origin
                        x_tr, y_tr, z_tr = x - soma_loc[0], y - soma_loc[1], z - soma_loc[2]
                        # phi rotation to bring axon into x-z plane
                        des_phi_rot = 0 - current_phi
                        x_tmp = x_tr * np.cos(des_phi_rot) - y_tr * np.sin(des_phi_rot)
                        y_tmp = x_tr * np.sin(des_phi_rot) + y_tr * np.cos(des_phi_rot)
                        x_tr, y_tr = x_tmp, y_tmp
                        # theta rotation to align axon with z-axis
                        des_theta_rot = -1 * (np.pi - current_theta)
                        z_tmp = z_tr * np.cos(des_theta_rot) - x_tr * np.sin(des_theta_rot)
                        x_tmp = z_tr * np.sin(des_theta_rot) + x_tr * np.cos(des_theta_rot)
                        x_tr, z_tr = x_tmp, z_tmp
                        seg_xyz_tr.append([x_tr, y_tr, z_tr])
                    sec_xyz_tr.append(seg_xyz_tr)
                    sec_lst.append(sec)
                sec_xyz_tr_plot = []
                for (sec, sec_coord) in zip(sec_lst, sec_xyz_tr):
                    seg_xyz_tr_plot = []
                    for (seg, seg_coord) in zip(sec, sec_coord):
                        x, y, z = seg_coord[0], seg_coord[1], seg_coord[2]
                        # theta rotation
                        z_tmp = z * np.cos(angle[0]) - x * np.sin(angle[0])
                        x_tmp = z * np.sin(angle[0]) + x * np.cos(angle[0])
                        x, z = x_tmp, z_tmp
                        # phi rotation
                        x_tmp = x * np.cos(angle[1]) - y * np.sin(angle[1])
                        y_tmp = x * np.sin(angle[1]) + y * np.cos(angle[1])
                        x, y = x_tmp, y_tmp
                        # translation to pos_neuron
                        x, y, z = x + pos_neuron[0], y + pos_neuron[1], z + pos_neuron[2]
                        seg_xyz_tr_plot.append([x, y, z])
                    sec_xyz_tr_plot.append(seg_xyz_tr_plot)
                sec_xyz_tr_plot = np.vstack(sec_xyz_tr_plot)
                return sec_xyz_tr_plot

            def _set_xtra_param(self, elec_field=None, elec_field2=None, pos_neuron=np.array([0, 0, 0]), angle=np.array([0, 0]), debug=False):
                from neuron import h
                axon_dir, axon_sph_dir, soma_loc, main_axon_coord = self._get_reference_loc()
                current_theta, current_phi = axon_sph_dir[1], axon_sph_dir[2]
                sec_xyz_tr = []
                sec_lst = []
                for sec in h.allsec():
                    if h.ismembrane('xtra', sec=sec):
                        seg_xyz_tr = []
                        for seg in sec:
                            x, y, z = seg.xtra.x, seg.xtra.y, seg.xtra.z
                            x_tr, y_tr, z_tr = x - soma_loc[0], y - soma_loc[1], z - soma_loc[2]
                            des_phi_rot = 0 - current_phi
                            x_tmp = x_tr * np.cos(des_phi_rot) - y_tr * np.sin(des_phi_rot)
                            y_tmp = x_tr * np.sin(des_phi_rot) + y_tr * np.cos(des_phi_rot)
                            x_tr, y_tr = x_tmp, y_tmp
                            des_theta_rot = -1 * (np.pi - current_theta)
                            z_tmp = z_tr * np.cos(des_theta_rot) - x_tr * np.sin(des_theta_rot)
                            x_tmp = z_tr * np.sin(des_theta_rot) + x_tr * np.cos(des_theta_rot)
                            x_tr, z_tr = x_tmp, z_tmp
                            seg_xyz_tr.append([x_tr, y_tr, z_tr])
                        sec_xyz_tr.append(seg_xyz_tr)
                        sec_lst.append(sec)
                for (sec, sec_coord) in zip(sec_lst, sec_xyz_tr):
                    for (seg, seg_coord) in zip(sec, sec_coord):
                        x, y, z = seg_coord[0], seg_coord[1], seg_coord[2]
                        z_tmp = z * np.cos(angle[0]) - x * np.sin(angle[0])
                        x_tmp = z * np.sin(angle[0]) + x * np.cos(angle[0])
                        x, z = x_tmp, z_tmp
                        x_tmp = x * np.cos(angle[1]) - y * np.sin(angle[1])
                        y_tmp = x * np.sin(angle[1]) + y * np.cos(angle[1])
                        x, y = x_tmp, y_tmp
                        x, y, z = x + pos_neuron[0], y + pos_neuron[1], z + pos_neuron[2]
                        # um -> mm scaling for eval_voltage
                        seg.xtra.es = elec_field.eval_voltage(x * 1e-3, y * 1e-3, z * 1e-3) if elec_field is not None else 0.0
                        if elec_field2 is not None:
                            seg.xtra.es2 = elec_field2.eval_voltage(x * 1e-3, y * 1e-3, z * 1e-3)
                        else:
                            seg.xtra.es2 = 0.0

            # Main simulation
            def stimulate(self, time_array, amp_array, amp_array2=None, sampling_rate=1e5,
                          delay_init=2, delay_final=2, plot=False, Vinit=-65, time_stamps=None,
                          save_state_show=False, l=0, myelin=True, use_savestate=True):
                from neuron import h
                from neuron.units import ms, mV

                # SaveState directory
                if myelin:
                    save_state_dir = os.path.join(self.save_path_plots, 'SaveState/myelin')
                else:
                    save_state_dir = os.path.join(self.save_path_plots, 'SaveState')
                os.makedirs(save_state_dir, exist_ok=True)

                delay_final = int(delay_final)
                delay_init = int(delay_init)

                save_state = os.path.join(
                    save_state_dir,
                    f'cell-{self.cell_id}_C_dt-{h.dt*1e3}us_delay-{delay_init}_myelin_{self.myelin}ms.bin'
                )

                # Create SaveState once (burn-in with zero stimulus)
                if use_savestate and not os.path.exists(save_state):
                    print("Creating Save State for the neuron type ....")
                    burn_in = delay_init  # ms
                    burn_in_sample = np.linspace(0, burn_in, int(sampling_rate * burn_in * 1e-3))
                    burn_in_amp = np.zeros(len(burn_in_sample))

                    self._t_vec_ss = h.Vector(burn_in_sample)
                    self._stim_waveform_ss = h.Vector(burn_in_amp)
                    self._stim_waveform_ss.play(h._ref_stim_xtra, self._t_vec_ss, 1)

                    self._t_vec_ss_2 = h.Vector(burn_in_sample)
                    self._stim_waveform_ss_2 = h.Vector(burn_in_amp)
                    self._stim_waveform_ss_2.play(h._ref_stim2_xtra, self._t_vec_ss_2, 1)

                    soma = list(h.allsec())[0]
                    self._soma_recording_vec = h.Vector().record(soma(0.5)._ref_v)
                    self._t_record_vec = h.Vector().record(h._ref_t)

                    h.finitialize(Vinit * mV)
                    h.continuerun((np.max(burn_in_sample)) * ms)

                    ss = h.SaveState()
                    ss.save()
                    sf = h.File(save_state)
                    ss.fwrite(sf)
                    print("Finished Creating the Save State for the neuron type")

                # Prepare burn-in/out padding for main stimulus
                burn_in = delay_init + 2  # ms
                burn_out = delay_final    # ms
                burn_in_sample = np.linspace(0, burn_in, int(sampling_rate * burn_in * 1e-3))
                burn_out_sample = np.linspace(0, burn_out, int(sampling_rate * burn_out * 1e-3))
                burn_in_amp = np.zeros(len(burn_in_sample))
                burn_out_amp = np.zeros(len(burn_out_sample))

                amp_array = np.hstack((burn_in_amp, amp_array, burn_out_amp))
                if amp_array2 is not None:
                    amp_array2 = np.hstack((burn_in_amp.copy(), amp_array2, burn_out_amp))
                else:
                    amp_array2 = np.zeros_like(amp_array)

                time_array_tmp = np.hstack((
                    burn_in_sample,
                    time_array + burn_in,
                    burn_out_sample + time_array[len(time_array) - 1] + burn_in
                ))
                time_array = time_array_tmp.copy()
                time_array_2 = time_array_tmp.copy()

                # Create stimulus vectors and attach plays
                self._t_vec = h.Vector(time_array)
                self._stim_waveform = h.Vector(amp_array)

                self._t_vec_2 = h.Vector(time_array_2)
                self._stim_waveform_2 = h.Vector(amp_array2)

                self._stim_waveform.play(h._ref_stim_xtra, self._t_vec, 1)
                self._stim_waveform_2.play(h._ref_stim2_xtra, self._t_vec_2, 1)

                # Recordings
                # Global time
                self._t_record_vec = h.Vector().record(h._ref_t)
                # Soma section & recording
                soma_sec = self._get_soma_section()
                self._soma_name = soma_sec.name()
                self._soma_recording_vec = h.Vector().record(soma_sec(0.5)._ref_v)

                # 1) MIDpoint axon (by path distance from soma)
                axon_mid_sec, axon_mid_loc, axon_mid_path_um = self._find_midpoint_axon()
                if axon_mid_sec is not None:
                    self._axon_mid_name = axon_mid_sec.name()
                    self._axon_mid_loc = float(axon_mid_loc)
                    self._axon_mid_path_um = float(axon_mid_path_um)
                    self._axon_mid_recording_vec = h.Vector().record(axon_mid_sec(axon_mid_loc)._ref_v)
                    print(f"[recording] mid-axon: {self._axon_mid_name} at x={self._axon_mid_loc:.3f} "
                          f"(path length {self._axon_mid_path_um:.1f} µm from soma)")
                else:
                    self._axon_mid_name = None
                    self._axon_mid_loc = None
                    self._axon_mid_path_um = None
                    self._axon_mid_recording_vec = None
                    print("[recording] no axon sections found; mid-axon recording skipped.")

                # 2) MIDpoint dendrite along the lineage soma -> farthest dend
                dend_sec, dend_loc, dend_path_um = self._find_farthest_dend_loc(metric="path")
                if dend_sec is not None:
                    mid_sec, mid_loc, mid_path_um = self._find_midpoint_on_lineage(
                        far_sec=dend_sec, far_x=dend_loc, far_dist_um=dend_path_um, soma_sec=soma_sec
                    )
                    if mid_sec is not None:
                        self._dend_mid_name = mid_sec.name()
                        self._dend_mid_loc = float(mid_loc)
                        self._dend_mid_path_um = float(mid_path_um)
                        self._dend_mid_recording_vec = h.Vector().record(mid_sec(mid_loc)._ref_v)
                        print(f"[recording] midpoint dendrite: {self._dend_mid_name} at x={self._dend_mid_loc:.3f} "
                              f"(path length {self._dend_mid_path_um:.1f} µm from soma)")
                    else:
                        self._dend_mid_name = None
                        self._dend_mid_loc = None
                        self._dend_mid_path_um = None
                        self._dend_mid_recording_vec = None
                else:
                    self._dend_mid_name = None
                    self._dend_mid_loc = None
                    self._dend_mid_path_um = None
                    self._dend_mid_recording_vec = None

                pc = h.ParallelContext()
                pc.set_maxstep(10)

                # Initialize / restore
                if use_savestate and os.path.exists(save_state):
                    ns = h.SaveState()
                    sf_new = h.File(save_state)
                    ns.fread(sf_new)
                    ns.restore(1)
                else:
                    h.finitialize(Vinit)
                    h.continuerun(np.max(time_array) + 1)  # ms

                # Copy out results to numpy
                self.t = np.array(self._t_record_vec)
                self.soma_recording = np.array(self._soma_recording_vec)
                self.axon_mid_recording = (np.array(self._axon_mid_recording_vec)
                                           if self._axon_mid_recording_vec is not None else None)
                self.dend_mid_recording = (np.array(self._dend_mid_recording_vec)
                                           if self._dend_mid_recording_vec is not None else None)

                # Output CSV with orientation metadata
                orientation_tag = f"orient{self.orientation_idx}" if self.orientation_idx is not None else "orientNA"
                out_dir = os.path.join(self.save_path_plots, "AllData", f"data_{orientation_tag}")
                os.makedirs(out_dir, exist_ok=True)
                max_amp = np.max(amp_array)
                vec_str = "_".join([f"{v:.2f}" for v in self.orientation_vec]) if self.orientation_vec is not None else "NA"
                base = (
                    f"cell{self.cell_id}"
                    f"__maxamp{max_amp:.3f}"
                )

                # Soma CSV
                soma_csv_path = os.path.join(out_dir, base + f"_vec_{vec_str}_soma_voltage.csv")
                df_soma = pd.DataFrame({
                    "time_ms": self.t,
                    "soma_mV": self.soma_recording,
                    "soma_section": self._soma_name,
                    "orientation_idx": self.orientation_idx,
                    "orientation_vec_x": self.orientation_vec[0] if self.orientation_vec is not None else np.nan,
                    "orientation_vec_y": self.orientation_vec[1] if self.orientation_vec is not None else np.nan,
                    "orientation_vec_z": self.orientation_vec[2] if self.orientation_vec is not None else np.nan,
                })
                df_soma.to_csv(soma_csv_path, index=False)
                print("Saved soma membrane potential trace to:", soma_csv_path)

                # Mid-axon CSV
                if self.axon_mid_recording is not None and self._axon_mid_name is not None:
                    axon_mid_csv_path = os.path.join(out_dir, base + f"_vec_{vec_str}_{self._axon_mid_name}_MID_AXON_voltage.csv")
                    df_axon_mid = pd.DataFrame({
                        "time_ms": self.t,
                        "axon_mid_mV": self.axon_mid_recording,
                        "axon_mid_section": self._axon_mid_name,
                        "axon_mid_loc_0to1": self._axon_mid_loc,
                        "axon_mid_path_from_soma_um": self._axon_mid_path_um,
                        "orientation_idx": self.orientation_idx,
                        "orientation_vec_x": self.orientation_vec[0] if self.orientation_vec is not None else np.nan,
                        "orientation_vec_y": self.orientation_vec[1] if self.orientation_vec is not None else np.nan,
                        "orientation_vec_z": self.orientation_vec[2] if self.orientation_vec is not None else np.nan,
                    })
                    #df_axon_mid.to_csv(axon_mid_csv_path, index=False)
                    print("Saved mid-axon membrane potential trace to:", axon_mid_csv_path)

                # Dendrite CSV (midpoint along lineage)
                if self.dend_mid_recording is not None and self._dend_mid_name is not None:
                    dend_mid_csv_path = os.path.join(out_dir, base + f"_vec_{vec_str}_{self._dend_mid_name}_MID_voltage.csv")
                    df_dend_mid = pd.DataFrame({
                        "time_ms": self.t,
                        "dendrite_mV": self.dend_mid_recording,
                        "dend_section": self._dend_mid_name,
                        "dend_loc_0to1": self._dend_mid_loc,
                        "dend_path_from_soma_um": self._dend_mid_path_um,
                        "orientation_idx": self.orientation_idx,
                        "orientation_vec_x": self.orientation_vec[0] if self.orientation_vec is not None else np.nan,
                        "orientation_vec_y": self.orientation_vec[1] if self.orientation_vec is not None else np.nan,
                        "orientation_vec_z": self.orientation_vec[2] if self.orientation_vec is not None else np.nan,
                    })
                    #df_dend_mid.to_csv(dend_mid_csv_path, index=False)
                    print("Saved midpoint dendrite membrane potential trace to:", dend_mid_csv_path)

                # Peaks from the soma recording (used by plot_sim_result)
                peaks, _ = find_peaks(self.soma_recording, prominence=40)
                idx = self.soma_recording[peaks] > -25
                peaks = peaks[idx]
                self.peaks = peaks.copy()
                t_peaks = self.t[peaks].copy()

                save_name = f"Soma_Membrane_Potential2_cell{self.cell_id}_T{h.celsius}_dt{h.dt}_delay{delay_init}_myelin{self.myelin}_maxamp{max_amp:.3f}.png"
                self.plot_sim_result(delay_init=delay_init, save_name=save_name, l=l, myelin=myelin)

                if time_stamps is not None:
                    self.peaks_lst = []
                    for i in range(len(time_stamps) - 1):
                        t_peaks_copy = t_peaks.copy()
                        idx_left = t_peaks_copy > time_stamps[i]
                        peaks_btw_time_stamps = peaks[idx_left]
                        t_peaks_copy = t_peaks_copy[idx_left]
                        idx_right = t_peaks_copy < time_stamps[i + 1]
                        peaks_btw_time_stamps = peaks_btw_time_stamps[idx_right]
                        self.peaks_lst.append(peaks_btw_time_stamps)

                if time_stamps is None:
                    return self.soma_recording, len(self.peaks), self.t
                else:
                    return self.soma_recording, np.array([len(peak) for peak in self.peaks_lst]).flatten(), self.t

            def plot_sim_result(self, show=True, delay_init=1000, save_name=None, l=0, myelin=None):
                if myelin is None:
                    myelin = self.myelin
                plt.figure(figsize=(9, 4))
                plt.plot(self.t[self.t > delay_init] - delay_init, self.soma_recording[self.t > delay_init])
                plt.plot(self.t[self.peaks] - delay_init, self.soma_recording[self.peaks], 'x')
                plt.title(f"Soma Membrane Potential {myelin}", fontsize=20)
                plt.xlabel("Time (ms)", fontsize=16)
                plt.ylabel("Membrane Potential (mV)", fontsize=16)
                plt.tight_layout()
                plots_dir = os.path.join(self.save_path_plots, "AllPlots", f"elecloc{l}")
                os.makedirs(plots_dir, exist_ok=True)
                # Handle absolute vs relative save_name
                if save_name is None:
                    out_path = os.path.join(plots_dir, "soma_membrane_potential.png")
                else:
                    out_path = save_name if os.path.isabs(save_name) else os.path.join(plots_dir, save_name)
                plt.savefig(out_path)
                if show:
                    plt.show()
                else:
                    plt.close()

            def plot_soma_and_dendrite(self, show=True, delay_init=0, save_name=None, l=0):
                """
                Plot soma, mid-axon, and midpoint dendrite (if present) on the same axes.
                """
                plt.figure(figsize=(10, 5))
                mask = self.t > delay_init
                t_rel = self.t[mask] - delay_init
                plt.plot(t_rel, self.soma_recording[mask], label=f"Soma ({self._soma_name})", lw=2)
                if self.axon_mid_recording is not None and self._axon_mid_name is not None:
                    lbl_axon = f"Mid axon ({self._axon_mid_name}, {self._axon_mid_path_um:.0f} µm)"
                    plt.plot(t_rel, self.axon_mid_recording[mask], label=lbl_axon, lw=1.6, alpha=0.95)
                if getattr(self, "dend_mid_recording", None) is not None and self._dend_mid_name is not None:
                    lbl_mid = f"Mid dend ({self._dend_mid_name}, {self._dend_mid_path_um:.0f} µm)"
                    plt.plot(t_rel, self.dend_mid_recording[mask], label=lbl_mid, lw=1.4, alpha=0.95)
                plt.title("Soma, Mid-Axon & Mid-Dendrite Membrane Potentials", fontsize=20)
                plt.xlabel("Time (ms)", fontsize=16)
                plt.ylabel("Membrane Potential (mV)", fontsize=16)
                plt.legend(fontsize=10)
                plt.tight_layout()
                plots_dir = os.path.join(self.save_path_plots, "AllPlots", f"elecloc{l}")
                os.makedirs(plots_dir, exist_ok=True)
                # Handle absolute vs relative save_name
                if save_name is None:
                    out_path = os.path.join(plots_dir, "soma_dend_mid_membrane_potential.png")
                else:
                    out_path = save_name if os.path.isabs(save_name) else os.path.join(plots_dir, save_name)
                plt.savefig(out_path)
                if show:
                    plt.show()
                else:
                    plt.close()

            # Cleanup
            def detach(self):
                """Detach all Vector.play and Vector.record hooks."""
                # Detach SaveState-related plays
                for v in [self._stim_waveform_ss, self._stim_waveform_ss_2]:
                    try:
                        if v is not None and hasattr(v, 'play_remove'):
                            v.play_remove()
                    except Exception:
                        pass
                # Detach main stimulus plays
                for v in [self._stim_waveform, self._stim_waveform_2]:
                    try:
                        if v is not None and hasattr(v, 'play_remove'):
                            v.play_remove()
                    except Exception:
                        pass
                # Detach recordings
                for v in [self._soma_recording_vec, self._axon_mid_recording_vec, self._dend_mid_recording_vec, self._t_record_vec]:
                    try:
                        if v is not None and hasattr(v, 'record_remove'):
                            v.record_remove()
                    except Exception:
                        pass
                # Drop vector refs
                for name in [
                    "_t_vec_ss", "_stim_waveform_ss", "_t_vec_ss_2", "_stim_waveform_ss_2",
                    "_t_vec", "_stim_waveform", "_t_vec_2", "_stim_waveform_2",
                    "_soma_recording_vec", "_axon_mid_recording_vec", "_dend_mid_recording_vec", "_t_record_vec"
                ]:
                    try:
                        setattr(self, name, None)
                    except Exception:
                        pass

            def close(self):
                """
                Detach plays/records and clear the synapse lists. Sections are deleted by the
                caller with 'forall delete_section()'.
                """
                self.detach()
                # Clear synapses and drives to drop Python references
                for name in ["exc_synapses", "exc_stims", "exc_netcons",
                             "inh_synapses", "inh_stims", "inh_netcons"]:
                    try:
                        lst = getattr(self, name, [])
                        lst.clear()
                        setattr(self, name, [])
                    except Exception:
                        pass
                # Drop big numpy arrays
                for name in ["soma_recording", "axon_mid_recording", "dend_mid_recording", "t", "peaks", "peaks_lst"]:
                    if hasattr(self, name):
                        try:
                            setattr(self, name, None)
                        except Exception:
                            pass

        # Expose high-level attributes and construct the cell
        self.myelin = myelin
        self.human_or_mice = human_or_mice
        self.cell_id = cell_id
        self.temp = temp
        self.dt = dt
        self.show_morphology_old = show_morphology_old
        self.elec_field = elec_field
        self.elec_field2 = elec_field2

        # Create the read_cell instance
        self.cell = read_cell(
            human_or_mice=self.human_or_mice,
            cell_id=self.cell_id,
            temp=self.temp,
            dt=self.dt,
            show_morphology_old=self.show_morphology_old,
            myelin=self.myelin,
            orientation_idx=self.orientation_idx,
            orientation_vec=self.orientation_vec
        )

    # High-level APIs
    def stimulate(self, time_array, amp_array, amp_array2=None, scale1=1, scale2=1, sampling_rate=1e5,
                  delay_init=2, delay_final=2, plot=False, Vinit=-65, time_stamps=None,
                  save_state_show=False, myelin=True, l=0, use_savestate=False):
        # per-orientation amplitude array
        path = os.path.join("AllData", f"data_orient{self.orientation_idx}")
        os.makedirs(path, exist_ok=True)

        amp_array = scale1 * amp_array
        np.save(os.path.join(path, f"Amp_array_orient{self.orientation_idx}_scale{scale1}.npy"), amp_array)

        if amp_array2 is not None:
            amp_array2 = scale2 * amp_array2

        return self.cell.stimulate(
            time_array=time_array,
            amp_array=amp_array,
            amp_array2=amp_array2,
            sampling_rate=sampling_rate,
            delay_init=delay_init,
            delay_final=delay_final,
            plot=plot,
            Vinit=Vinit,
            save_state_show=save_state_show,
            myelin=myelin,
            l=self.orientation_idx,
            use_savestate=use_savestate
        )

    def _set_xtra_param(self, pos_neuron=np.array([0, 0, 0]), angle=np.array([0, 0]), debug=False):
        self.cell._set_xtra_param(elec_field=self.elec_field, elec_field2=self.elec_field2,
                                  pos_neuron=pos_neuron, angle=angle, debug=debug)

    def _translate_rotate_neuron(self, pos_neuron=np.array([0, 0, 0]), angle=np.array([0, 0]), plot=False):
        return self.cell._translate_rotate_neuron(pos_neuron=pos_neuron, angle=angle, plot=plot)

    def _reset_elec_field(self, elec_field):
        self.elec_field = elec_field
        self.cell.elec_field = elec_field

    def plot_sim_result(self, show=True, delay_init=1000, save_name=None):
        self.cell.plot_sim_result(show=show, delay_init=delay_init, save_name=save_name)

    def plot_soma_and_dendrite(self, show=True, delay_init=0, save_name=None):
        """See read_cell.plot_soma_and_dendrite()."""
        l = self.orientation_idx if self.orientation_idx is not None else 0
        return self.cell.plot_soma_and_dendrite(show=show, delay_init=delay_init, save_name=save_name, l=l)

    def get_voltage_metrics(self, *args, **kwargs):
        return self.cell.get_voltage_metrics(*args, **kwargs)

    # Cleanup passthrough
    def detach(self):
        """Detach Vector.play and Vector.record from this neuron."""
        if hasattr(self, "cell") and self.cell is not None:
            try:
                self.cell.detach()
            except Exception as e:
                print(f"[warn] detach() failed: {e}")

    def close(self):
        """Free NEURON resources. Call before delete_section()."""
        if hasattr(self, "cell") and self.cell is not None:
            try:
                self.cell.close()
            except Exception as e:
                print(f"[warn] close() failed: {e}")
