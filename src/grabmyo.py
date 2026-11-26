import wfdb
import numpy as np

UNUSED = [16, 23, 24, 31]
KEEP = [i for i in range(32) if i not in UNUSED]

def load_trial(session, participant, gesture, trial, root="data/grabmyo"):
    name = f"session{session}_participant{participant}_gesture{gesture}_trial{trial}"
    path = f"{root}/Session{session}/session{session}_participant{participant}/{name}"
    rec = wfdb.rdrecord(path)
    return rec.p_signal[:, KEEP]

def windows(emg, fs=2048, win_ms=200, step_ms=100):
    w = int(fs * win_ms / 1000)
    s = int(fs * step_ms / 1000)
    return np.stack([emg[i:i + w] for i in range(0, len(emg) - w + 1, s)])

def features(win):
    mav = np.mean(np.abs(win), axis=1)
    wl = np.sum(np.abs(np.diff(win, axis=1)), axis=1)
    return np.hstack([mav, wl])

def build_session(session, participant, gestures=range(1, 18), trials=range(1, 8)):
    X, y = [], []
    for g in gestures:
        for t in trials:
            f = features(windows(load_trial(session, participant, g, t)))
            X.append(f)
            y += [g] * len(f)
    return np.vstack(X), np.array(y)
