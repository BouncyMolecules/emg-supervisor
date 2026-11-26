import wfdb

path = "data/grabmyo/Session1/session1_participant1/session1_participant1_gesture1_trial1"
rec = wfdb.rdrecord(path)

print(rec.fs)
print(rec.p_signal.shape)
print(rec.sig_name)

import numpy as np

unused = [16, 23, 24, 31]
keep = [i for i in range(32) if i not in unused]
emg = rec.p_signal[:, keep]

print(emg.shape)
print(np.abs(rec.p_signal[:, unused]).max())
print(np.abs(emg).max())