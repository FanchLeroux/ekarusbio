# %%

import numpy as np

# %%

def rotation(theta: float) -> np.ndarray:
    """
    Returns the rotation matrix for a given angle theta (in radians).
    """
    return np.array([[np.cos(theta), np.sin(theta)],
                     [-np.sin(theta),  np.cos(theta)]])

def wave_plate(retardance: float, theta: float=0.0) -> np.ndarray:
    """
    Returns the Jones matrix for a plate of retardance retardance (in radians) oriented at angle theta (in radians).
    """
    return rotation(-theta) @ np.array([[1.0, 0.0],
                     [0.0, np.exp(1j * retardance)]]) @ rotation(theta)

def polarizer(theta: float) -> np.ndarray:
    """
    Returns the Jones matrix for a polarizer oriented at angle theta (in radians).
    """
    return rotation(-theta) @ np.array([[1.0, 0.0],
                     [0.0, 0.0]]) @ rotation(theta)

# %%

input_deg = 45.0 # [degrees]
hwp_deg = 45.0 # [degrees]

input_rad = np.deg2rad(input_deg)
hwp_rad = np.deg2rad(hwp_deg)

output = polarizer(input_rad) @ wave_plate(np.pi, hwp_rad) @ np.array([[np.cos(input_rad)], [np.sin(input_rad)]])

print(f"output = {(np.real(np.conj(output).T @ output)).item()}")  # Output intensity

# %%
