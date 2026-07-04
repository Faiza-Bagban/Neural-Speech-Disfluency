# import numpy as np
# import librosa
# import scipy.linalg
# from pystoi import stoi # Optional for quality validation

# def get_lpc_stats(y, order=12):
#     """Calculate LPC vector and gain."""
#     a = librosa.lpc(y, order=order)
#     # Gain G^2 is the variance of the prediction error
#     res = y - scipy.signal.lfilter([0] + list(-a[1:]), [1], y)
#     gain = np.var(res)
#     return a, gain

# def calculate_llr(a_clean, a_enh, R_clean):
#     """Log-Likelihood Ratio (LLR). Usually < 2."""
#     num = np.dot(np.dot(a_enh, R_clean), a_enh.T)
#     den = np.dot(np.dot(a_clean, R_clean), a_clean.T)
#     return np.log(num / den)

# def calculate_isd(a_clean, a_enh, R_clean, g_clean, g_enh):
#     """Itakura-Saito Distance (ISD). Usually < 100."""
#     term1 = (g_clean / g_enh) * (np.dot(np.dot(a_enh, R_clean), a_enh.T) / np.dot(np.dot(a_clean, R_clean), a_clean.T))
#     term2 = np.log(g_enh / g_clean) - 1
#     return term1 + term2

# # Logic: Loop through your 28k records, load orig/rem files, and apply these functions.

import pandas as pd
import numpy as np
import librosa
import os
import scipy.signal
from scipy.linalg import toeplitz
from tqdm import tqdm

def get_lpc_and_autocorr(y, order=12):
    """Calculates LPC coefficients and the autocorrelation matrix R."""
    # LPC coefficients (a)
    a = librosa.lpc(y, order=order)
    # Autocorrelation (r) and Matrix (R)
    r = librosa.autocorrelate(y, max_size=order + 1)
    R = toeplitz(r[:order + 1])
    # LPC Gain (G)
    res = y - scipy.signal.lfilter([0] + list(-a[1:]), [1], y)
    gain = np.var(res)
    return a, R, gain

def main():
    # 1. Load your merged data
    results_path = 'outputs/reports/batch_results.csv'
    labels_path = 'data/SEP-28k_labels.csv'
    
    results_df = pd.read_csv(results_path)
    labels_df = pd.read_csv(labels_path)

    # Reconstruct IDs for matching
    results_df['file_id'] = results_df['file'].str.replace('.wav', '', regex=False).str.replace('rem_', '', regex=False)
    labels_df['full_id'] = labels_df['Show'].astype(str) + "_" + labels_df['EpId'].astype(str) + "_" + labels_df['ClipId'].astype(str)
    merged_df = pd.merge(results_df, labels_df, left_on='file_id', right_on='full_id')

    final_metrics = []
    print(f"🚀 Calculating Objective Measures for {len(merged_df)} records...")

    # 2. Loop through files
    for _, row in tqdm(merged_df.iterrows(), total=len(merged_df)):
        try:
            orig_path = os.path.join('clips', row['file'])
            rem_path = os.path.join('outputs/batch_remediated', f"rem_{row['file']}")
            
            if not os.path.exists(orig_path) or not os.path.exists(rem_path):
                continue

            y_c, _ = librosa.load(orig_path, sr=16000)
            y_e, _ = librosa.load(rem_path, sr=16000)
            n = min(len(y_c), len(y_e))
            y_c, y_e = y_c[:n], y_e[:n]

            # Get LPC Stats
            ac, Rc, Gc = get_lpc_and_autocorr(y_c)
            ae, Re, Ge = get_lpc_and_autocorr(y_e)

            # --- LLR: Log Likelihood Ratio ---
            num = np.dot(np.dot(ae, Rc), ae.T)
            den = np.dot(np.dot(ac, Rc), ac.T)
            llr = np.log10(num / den)

            # --- ISD: Itakura-Saito Distance ---
            isd = (Gc/Ge) * (num/den) + np.log10(Ge/Gc) - 1

            # --- Segmental SNR Increment ---
            frame_len = int(0.030 * 16000) # 30ms frames
            snr_vals = []
            for i in range(0, n - frame_len, frame_len):
                clean_f = y_c[i:i+frame_len]
                enh_f = y_e[i:i+frame_len]
                sig_p = np.sum(clean_f**2)
                err_p = np.sum((clean_f - enh_f)**2) + 1e-10
                snr_vals.append(10 * np.log10(sig_p / err_p))
            
            final_metrics.append({
                'file': row['file'],
                'LLR': llr,
                'ISD': isd,
                'SegSNR': np.mean(snr_vals)
            })
        except Exception:
            continue

    # 3. Final Summary Table
    df_metrics = pd.DataFrame(final_metrics)
    print("\n" + "="*45)
    print("🏁 FINAL OBJECTIVE MEASURES (PHASE 2)")
    print("="*45)
    print(f"Mean LLR:    {df_metrics['LLR'].mean():.4f} (Target < 2)")
    print(f"Mean ISD:    {df_metrics['ISD'].mean():.4f} (Target < 100)")
    print(f"Mean SegSNR: {df_metrics['SegSNR'].mean():.4f} dB")
    print("="*45)
    
    df_metrics.to_csv('outputs/reports/final_objective_measures.csv', index=False)

if __name__ == "__main__":
    main()