"""SOJOURNER_1_CONTROLLER controller."""

from controller import Robot
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

print("Controller ready")

# --------- Robot initialization--------- #

robot = Robot()
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

# --------- Constants --------- #

g = 9.81
deg_15 = np.pi / 12
deg_30 = np.pi / 6
deg_45 = np.pi / 4
deg_60 = np.pi / 3
deg_75 = 5 * np.pi / 12
deg_90 = np.pi / 2

# --------- Device Initialization --------- #

# Motors (Actuators)

FRW = robot.getDevice("FrontRightWheel")
FRW.setPosition(float("inf"))
FRW.setVelocity(0)

FLW = robot.getDevice("FrontLeftWheel")
FLW.setPosition(float("inf"))
FLW.setVelocity(0)

MRW = robot.getDevice("MiddleRightWheel")
MRW.setPosition(float("inf"))
MRW.setVelocity(0)

MLW = robot.getDevice("MiddleLeftWheel")
MLW.setPosition(float("inf"))
MLW.setVelocity(0)

BRW = robot.getDevice("BackRightWheel")
BRW.setPosition(float("inf"))
BRW.setVelocity(0)

BLW = robot.getDevice("BackLeftWheel")
BLW.setPosition(float("inf"))
BLW.setVelocity(0)

FLA = robot.getDevice("FrontLeftArm")
FLA.setPosition(0)
FLA.setVelocity(1.0)

FRA = robot.getDevice("FrontRightArm")
FRA.setPosition(0)
FRA.setVelocity(1.0)

BLA = robot.getDevice("BackLeftArm")
BLA.setPosition(0)
BLA.setVelocity(1.0)

BRA = robot.getDevice("BackRightArm")
BRA.setPosition(0)
BRA.setVelocity(1.0)

# Sensors

inertial_unit = robot.getDevice("inertial unit")
inertial_unit.enable(timestep)

accelerometer = robot.getDevice("accelerometer")
accelerometer.enable(timestep)

lidar = robot.getDevice("lidar")
lidar.enable(timestep)
lidar.enablePointCloud()

camera = robot.getDevice("camera")
camera.enable(timestep)

# Front Right Arm
FRA_S = robot.getDevice("FRA_sensor")
FRA_S.enable(timestep)

# Front Left Arm
FLA_S = robot.getDevice("FLA_sensor")
FLA_S.enable(timestep)

# Back Left Arm
BLA_S = robot.getDevice("BLA_sensor")
BLA_S.enable(timestep)

# Back Right Arm
BRA_S = robot.getDevice("BRA_sensor")
BRA_S.enable(timestep)

# --------- Data acquisition --------- #

def get_accelerometer_data():
    ax, ay, az = accelerometer.getValues()
    ax_drift = 0.011841588989191252
    ay_drift = 0.0056028751982618984

    if (not active) or rotation or setting_arms:
        return 0,0,0

    return ax - ax_drift, ay - ay_drift, az 

def get_inertial_unit_data():
    roll, pitch, yaw = inertial_unit.getRollPitchYaw()
    return roll, pitch, yaw

def get_arm_positions():
    return (
        FRA_S.getValue(),
        FLA_S.getValue(),
        BRA_S.getValue(),
        BLA_S.getValue()
    )
    

def get_lidar_data():
    ranges = lidar.getRangeImage()
    return ranges

# --------- State variables --------- #

x = -2.75
y = -2.75
z = 0.0
vx = 0.0
vy = 0.0
vz = 0.0
V = 0
rover_state = "steering"

# --------- Basic motion --------- #

def set_wheel_velocities(vFRW,vFLW,vMRW,vMLW,vBRW,vBLW):
    FRW.setVelocity(vFRW)
    FLW.setVelocity(vFLW)
    MRW.setVelocity(vMRW)
    MLW.setVelocity(vMLW)
    BRW.setVelocity(vBRW)
    BLW.setVelocity(vBLW)

def set_joint_position(joint, position):
    joint.setPosition(position)

arm_state = 0        # 0=FRA, 1=FLA, 2=BRA, 3=BLA
setting_arms = False

def set_arm_positions(pFRA, pFLA, pBRA, pBLA):
    global arm_state, setting_arms, rover_state
    TOLERANCE = 1e-1

    arms = [
        (FRA, pFRA),  # 0
        (FLA, pFLA),  # 1
        (BRA, pBRA),  # 2
        (BLA, pBLA),  # 3
    ]

    FRA_pos, FLA_pos, BRA_pos, BLA_pos = get_arm_positions()
    positions = [FRA_pos, FLA_pos, BRA_pos, BLA_pos]
    targets = [pFRA, pFLA, pBRA, pBLA]
    if all(abs(p - t) <= TOLERANCE for p, t in zip(positions, targets)):
        return True
    setting_arms = True
    joint, target = arms[arm_state]
    current_pos = positions[arm_state]

    # Move current arm
    set_joint_position(joint, target)

    # Check tolerance
    if abs(current_pos - target) <= TOLERANCE:
        arm_state += 1

        # Finished all arms
        if arm_state == len(arms):
            arm_state = 0
            setting_arms = False

            targets = [pFRA, pFLA, pBRA, pBLA]
            if all(abs(p - t) <= TOLERANCE for p, t in zip(positions, targets)):
                return True

    return False


def rotate(clockwise, v):
    global rover_state
    rover_state = "rotating"
    arms_set = set_arm_positions(deg_45,-deg_45,-deg_45,deg_45)
    if clockwise:
        v = -v
    if arms_set:
        set_wheel_velocities(-v,v,-v,v,-v,v)

def stop_motion():
    global V
    V = 0
    set_wheel_velocities(0, 0, 0, 0, 0, 0)

# --------- Kinematics --------- #

arms_angle = 0

def move_at_angle(alpha_deg, v):
    global arms_angle, V, rover_state
    alpha_deg = (alpha_deg + 180) % 360 - 180

    if abs(alpha_deg) > 90:
        alpha_deg -= 180 * np.sign(alpha_deg)
        v = -v

    alpha_rad = np.deg2rad(alpha_deg)
    arms_angle = alpha_deg

    if set_arm_positions(*(alpha_rad,) * 4):
        rover_state = "moving"
        set_wheel_velocities(*(v,) * 6)
        V = v


def set_yaw(ψ):
    roll, pitch, yaw = get_inertial_unit_data()
    tol = 1e-2
    ψ = (ψ * np.pi / 180 + np.pi) % (2 * np.pi) - np.pi
    err = (ψ - yaw + np.pi) % (2 * np.pi) - np.pi
    if abs(err) > tol:
        rotate(clockwise=err < 0, v=3)
        return False
    stop_motion()
    return True

# --------- Odometry --------- #

def get_pose_odom():
    roll, pitch, yaw = get_inertial_unit_data()
    global x, y, z, arms_angle, V, rover_state
    theta = np.deg2rad(arms_angle)
    theta = theta - yaw
    wheel_radius = 0.03
    v = V*wheel_radius
    if rover_state == "rotating" or rover_state == "steering":
        v = 0
    vx = v*math.cos(theta)
    vy = v*math.sin(theta)
    x = x + vx*dt
    y = y + vy*dt
    return x,y

# --------- Navigation --------- #

def nav2pose(waypoint):
    tol = 0.01
    min_v = 5
    max_v = 6
    K_P = 2
    x,y = get_pose_odom()
    x_target = waypoint[0]
    y_target = waypoint[1]
    ψ_target = waypoint[2]
    dx = x_target - x
    dy = y_target - y
    dist = math.hypot(dx, dy)
    theta = math.degrees(math.atan2(dy, dx))
    v = dist * K_P
    v = min(v, max_v)
    if dist > tol:
        v = max(v, min_v)
    v = 5
    move_at_angle(theta,v)
    if dist < tol:
        stop_motion()
        return True

# --------- Mapping --------- #

# --------- Mapping --------- #

RESOLUTION = 0.05          
MAP_SIZE = 196             
LOG_ODDS_FREE = -0.4
LOG_ODDS_OCC  = 0.85
L_MIN, L_MAX  = -5.0, 5.0

RAY_STRIDE = 3
MAX_RANGE = MAP_SIZE * RESOLUTION * 0.45   
log_odds_map = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float32)

# =======================
# UTILITIES
# =======================

def polar2cartesian(r, theta):
    return r * math.cos(theta), r * math.sin(theta)


def world_to_grid(x, y):
    gx = int(x / RESOLUTION + MAP_SIZE // 2)
    gy = int(y / RESOLUTION + MAP_SIZE // 2)
    return gx, gy


def bresenham(x0, y0, x1, y1):
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1

    if dx > dy:
        err = dx / 2.0
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy

    points.append((x1, y1))
    return points


def update_ray(x0, y0, x1, y1):
    gx0, gy0 = world_to_grid(x0, y0)
    gx1, gy1 = world_to_grid(x1, y1)

    if not (0 <= gx0 < MAP_SIZE and 0 <= gy0 < MAP_SIZE):
        return
    if not (0 <= gx1 < MAP_SIZE and 0 <= gy1 < MAP_SIZE):
        return

    cells = bresenham(gx0, gy0, gx1, gy1)

    for gx, gy in cells[:-1]:
        log_odds_map[gy, gx] += LOG_ODDS_FREE

    gx, gy = cells[-1]
    log_odds_map[gy, gx] += LOG_ODDS_OCC


def update_mapping(x_odom, y_odom, yaw):
    y_odom = -y_odom
    yaw    = -yaw

    lidar_x = 0.24
    lidar_y = -0.16

    ranges = get_lidar_data()
    angle_min = -math.pi
    angle_inc = 2 * math.pi / len(ranges)

    lidar_wx = x_odom + math.cos(yaw) * lidar_x - math.sin(yaw) * lidar_y
    lidar_wy = y_odom + math.sin(yaw) * lidar_x + math.cos(yaw) * lidar_y

    for i in range(0, len(ranges), RAY_STRIDE):
        r = ranges[i]
        if not np.isfinite(r) or r < 0.05:
            continue

        r = min(r, MAX_RANGE)

        theta = angle_min + i * angle_inc
        lx, ly = polar2cartesian(r, theta)

        wx = lidar_wx + math.cos(yaw) * lx - math.sin(yaw) * ly
        wy = lidar_wy + math.sin(yaw) * lx + math.cos(yaw) * ly

        update_ray(lidar_wx, lidar_wy, wx, wy)

    np.clip(log_odds_map, L_MIN, L_MAX, out=log_odds_map)


# =======================
# VISUALIZATION
# =======================

blue_cmap = LinearSegmentedColormap.from_list(
    "blue_map",
    [
        (0.0, "white"),
        (0.6, "#bfe9ff"),
        (1.0, "#0047ab"),
    ]
)

fig, ax = plt.subplots(figsize=(6, 6), facecolor="black")
ax.set_facecolor("black")

img = ax.imshow(
    np.zeros((MAP_SIZE, MAP_SIZE)),
    origin="lower",
    cmap=blue_cmap,
    vmin=0.0,
    vmax=1.0,
    interpolation="nearest"
)

ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])

plt.ion()
plt.show()


COST_GAIN = 2.5      
COST_POWER = 7


def plot_map(x, y, yaw, target):

    prob = 1.0 / (1.0 + np.exp(-log_odds_map))
    cost = gaussian_filter(prob ** 2.5, sigma=1.1)

    cost /= cost.max() + 1e-6

    img.set_data(cost)
    img.set_clim(0.0, 1.0)

    ax.set_title(
        f"x={x:.2f} m, y={y:.2f} m, yaw={math.degrees(yaw):.1f}°\n"
        f"Navigating to target: ({target[0]:.2f}, {target[1]:.2f})",
        color="#9ffcff",
        fontfamily="monospace",
        fontsize=11,
        fontweight="bold"
    )

    fig.canvas.draw()
    fig.canvas.flush_events()


