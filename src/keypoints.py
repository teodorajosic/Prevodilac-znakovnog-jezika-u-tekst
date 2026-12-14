import numpy as np

from config import FEATURES, HAND_SIZE, POSE_SIZE

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


def extract_keypoints(results) -> np.ndarray:
    if results.pose_landmarks:
        pose = np.array([[p.x, p.y, p.z, p.visibility] for p in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(POSE_SIZE)
    if results.left_hand_landmarks:
        left = np.array([[p.x, p.y, p.z] for p in results.left_hand_landmarks.landmark]).flatten()
    else:
        left = np.zeros(HAND_SIZE)
    if results.right_hand_landmarks:
        right = np.array([[p.x, p.y, p.z] for p in results.right_hand_landmarks.landmark]).flatten()
    else:
        right = np.zeros(HAND_SIZE)
    return np.concatenate([pose, left, right])


def normalize(sequences: np.ndarray) -> np.ndarray:
    x = np.asarray(sequences, dtype=np.float32)
    single = x.ndim == 2
    if single:
        x = x[None]
    n, t, _ = x.shape

    pose = x[:, :, :POSE_SIZE].reshape(n, t, 33, 4).copy()
    hands = x[:, :, POSE_SIZE:].reshape(n, t, 42, 3).copy()

    ls, rs = pose[:, :, LEFT_SHOULDER, :2], pose[:, :, RIGHT_SHOULDER, :2]
    width = np.linalg.norm(ls - rs, axis=-1)
    valid = width > 0.05
    center = np.full((n, 2), 0.5, dtype=np.float32)
    scale = np.full((n,), 0.4, dtype=np.float32)
    for i in range(n):
        if valid[i].any():
            center[i] = np.median(((ls[i] + rs[i]) / 2)[valid[i]], axis=0)
            scale[i] = np.median(width[i][valid[i]])
    c = center[:, None, None, :]
    s = scale[:, None, None, None]

    pose_present = np.abs(pose).sum(-1, keepdims=True) > 0
    pose[..., :2] = np.where(pose_present, (pose[..., :2] - c) / s, 0)
    hand_present = np.abs(hands).sum(-1, keepdims=True) > 0
    hands[..., :2] = np.where(hand_present, (hands[..., :2] - c) / s, 0)

    out = np.concatenate([pose.reshape(n, t, -1), hands.reshape(n, t, -1)], axis=-1)
    assert out.shape[-1] == FEATURES
    return out[0] if single else out
