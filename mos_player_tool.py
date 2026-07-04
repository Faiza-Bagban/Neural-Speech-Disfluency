# import pandas as pd
# import os
# import tkinter as tk
# from tkinter import messagebox
# import pygame

# # Initialize Pygame for audio
# pygame.mixer.init()

# class MOSPlayerApp:
#     def __init__(self, master, samples_df):
#         self.master = master
#         self.master.title("Phase 2: Subjective Listening Test (MOS)")
#         self.master.geometry("500x450")
        
#         self.samples_df = samples_df
#         self.current_idx = 0
#         self.ratings = []

#         # UI Elements
#         self.info_label = tk.Label(master, text="", font=("Arial", 12, "bold"), pady=10)
#         self.info_label.pack()

#         self.file_label = tk.Label(master, text="", font=("Arial", 10))
#         self.file_label.pack()

#         # Play Buttons
#         btn_frame = tk.Frame(master, pady=20)
#         btn_frame.pack()
        
#         self.btn_orig = tk.Button(btn_frame, text="▶ Play Enhanced", bg="#008080", width=15, command=self.play_original)
#         self.btn_orig.grid(row=0, column=1, padx=10)
        
#         self.btn_enh = tk.Button(btn_frame, text="▶ Play Origional", bg="#ff7f7f", fg="white", width=15, command=self.play_enhanced)
#         self.btn_enh.grid(row=0, column=0, padx=10)

#         # Rating Buttons
#         tk.Label(master, text="Rate Enhanced Quality (1-5):", font=("Arial", 10, "italic")).pack()
#         rate_frame = tk.Frame(master, pady=10)
#         rate_frame.pack()
        
#         for i in range(1, 6):
#             btn = tk.Button(rate_frame, text=str(i), width=5, command=lambda r=i: self.submit_rating(r))
#             btn.grid(row=0, column=i-1, padx=5)

#         self.progress_label = tk.Label(master, text="", pady=20)
#         self.progress_label.pack()

#         self.load_sample()

#     def load_sample(self):
#         if self.current_idx < len(self.samples_df):
#             row = self.samples_df.iloc[self.current_idx]
#             self.current_file = row['file']
#             self.current_db = row['dB_Level']
            
#             self.info_label.config(text=f"Testing: {self.current_db} dB Category")
#             self.file_label.config(text=f"File: {self.current_file}")
#             self.progress_label.config(text=f"Progress: {self.current_idx + 1} / {len(self.samples_df)}")
#         else:
#             self.finish()

#     def play_audio(self, path):
#         if os.path.exists(path):
#             pygame.mixer.music.load(path)
#             pygame.mixer.music.play()
#         else:
#             messagebox.showerror("Error", f"File not found: {path}")

#     def play_original(self):
#         path = os.path.join("clips", self.current_file)
#         self.play_audio(path)

#     def play_enhanced(self):
#         path = os.path.join("outputs", "batch_remediated", f"rem_{self.current_file}")
#         self.play_audio(path)

#     def submit_rating(self, rating):
#         pygame.mixer.music.stop()
#         self.ratings.append({
#             'dB_Level': self.current_db,
#             'file': self.current_file,
#             'Rating': rating
#         })
#         self.current_idx += 1
#         self.load_sample()

#     def finish(self):
#         final_df = pd.DataFrame(self.ratings)
#         final_df.to_csv("outputs/reports/subjective_results.csv", index=False)
#         messagebox.showinfo("Done!", "Test Complete! Data saved to outputs/reports/subjective_results.csv")
#         self.master.destroy()

# # Load the 25 samples we identified earlier
# results_path = 'outputs/reports/batch_results.csv'
# res_df = pd.read_csv(results_path).sort_values(by='file').reset_index(drop=True)
# res_df['dB_Level'] = pd.qcut(res_df.index, q=5, labels=[5, 10, 15, 20, 25])

# samples = []
# for db in [5, 10, 15, 20, 25]:
#     subset = res_df[(res_df['dB_Level'] == db) & (res_df['edit_dist'] > 0)].head(5)
#     samples.append(subset)
# test_list = pd.concat(samples)

# # Run App
# root = tk.Tk()
# app = MOSPlayerApp(root, test_list)
# root.mainloop()





import pandas as pd
import os
import tkinter as tk
from tkinter import messagebox, simpledialog
import pygame

pygame.mixer.init()

class MOSPlayerApp:
    def __init__(self, master, samples_df, participant_id):
        self.master = master
        self.master.title(f"Subjective Test - Participant: {participant_id}")
        self.master.geometry("500x450")
        
        self.samples_df = samples_df
        self.participant_id = participant_id
        self.current_idx = 0
        self.ratings = []

        self.info_label = tk.Label(master, text="", font=("Arial", 12, "bold"), pady=10)
        self.info_label.pack()

        self.file_label = tk.Label(master, text="", font=("Arial", 10))
        self.file_label.pack()

        btn_frame = tk.Frame(master, pady=20)
        btn_frame.pack()
        
        # Color coding: Teal for remediated, Salmon for original
        self.btn_enh = tk.Button(btn_frame, text="▶ Play Origional", bg="#ff7f7f", fg="white", width=18, command=self.play_enhanced)
        self.btn_enh.grid(row=0, column=0, padx=10) 

        self.btn_orig = tk.Button(btn_frame, text="▶ Play Enhanced", bg="#008080", width=18, command=self.play_original)
        self.btn_orig.grid(row=0, column=1, padx=10)

        tk.Label(master, text="Rate Remediated Quality (1-5):", font=("Arial", 10, "italic")).pack()
        rate_frame = tk.Frame(master, pady=10)
        rate_frame.pack()
        
        for i in range(1, 6):
            btn = tk.Button(rate_frame, text=str(i), width=5, command=lambda r=i: self.submit_rating(r))
            btn.grid(row=0, column=i-1, padx=5)

        self.progress_label = tk.Label(master, text="", pady=20)
        self.progress_label.pack()

        self.load_sample()

    def load_sample(self):
        if self.current_idx < len(self.samples_df):
            row = self.samples_df.iloc[self.current_idx]
            self.current_file = row['file']
            self.current_db = row['dB_Level']
            
            self.info_label.config(text=f"Testing: {self.current_db} dB Noise Level")
            self.file_label.config(text=f"Sample: {self.current_idx + 1}")
            self.progress_label.config(text=f"Participant Progress: {self.current_idx + 1} / {len(self.samples_df)}")
        else:
            self.finish()

    def play_audio(self, path):
        if os.path.exists(path):
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        else:
            messagebox.showerror("Error", f"Audio file not found: {path}")

    def play_original(self):
        path = os.path.join("clips", self.current_file)
        self.play_audio(path)

    def play_enhanced(self):
        path = os.path.join("outputs", "batch_remediated", f"rem_{self.current_file}")
        self.play_audio(path)

    def submit_rating(self, rating):
        pygame.mixer.music.stop()
        self.ratings.append({
            'Participant_ID': self.participant_id,
            'dB_Level': self.current_db,
            'file': self.current_file,
            'Rating': rating
        })
        self.current_idx += 1
        self.load_sample()

    def finish(self):
        final_df = pd.DataFrame(self.ratings)
        csv_path = "outputs/reports/subjective_results.csv"
        
        # Append logic: If file exists, don't write header
        file_exists = os.path.isfile(csv_path)
        final_df.to_csv(csv_path, mode='a', index=False, header=not file_exists)
        
        messagebox.showinfo("Done!", f"Thank you Participant {self.participant_id}!")
        self.master.destroy()

# Initialization
root = tk.Tk()
root.withdraw() # Hide main window to show dialog
p_id = simpledialog.askstring("Participant Info", "Please enter Student Name/ID:")

if p_id:
    root.deiconify() # Show main window again
    test_list = pd.read_csv("outputs/reports/synced_test_list.csv")
    app = MOSPlayerApp(root, test_list, p_id)
    root.mainloop()
else:
    root.destroy()