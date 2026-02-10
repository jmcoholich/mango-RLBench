"""
modified from https://github.com/Pradn1l/Rospy-FK-7Axis-Robot/blob/main/direct_kinematics.py
arm parameters: https://frankaemika.github.io/docs/control_parameters.html

Takes joint positions in radians and returns 4x4 transformation matrix of the end effector
"""

import numpy as np
# from sympy import sin, cos

def _get_Tmat(dh):
    # Define Transformation matrix based on DH params
    # https://en.wikipedia.org/wiki/Denavit%E2%80%93Hartenberg_parameters#Modified_DH_parameters
    alpha = dh[0]
    a = dh[1]
    d = dh[2]
    q = dh[3]
    cos = np.cos
    sin = np.sin
    output = np.array([
        [cos(q), -sin(q), 0, a],
        [sin(q)*cos(alpha), cos(q)*cos(alpha), -sin(alpha), -sin(alpha)*d],
        [sin(q)*sin(alpha), cos(q)*sin(alpha),  cos(alpha),  cos(alpha)*d],
        [   0,  0,  0,  1],
                ])
    return output

def franka_fk(joint_var):
    assert len(joint_var) == 7
    dh_parameters = np.array([
        [ 0,      0,        0.333,   joint_var[0]],
        [-np.pi/2,   0,        0,       joint_var[1]],
        [ np.pi/2,   0,        0.316,   joint_var[2]],
        [ np.pi/2,   0.0825,   0,       joint_var[3]],
        [-np.pi/2,  -0.0825,   0.384,   joint_var[4]],
        [ np.pi/2,   0,        0,       joint_var[5]],
        [ np.pi/2,   0.088,    0.107,   joint_var[6]],
        ])

    eef_T = np.array([  # from Franka Desk. This corresponds to a neg 45 degree rotation about z, which is weird.
        [0.5**0.5, 0.5**0.5, 0, 0],
        [-0.5**0.5, 0.5**0.5, 0, 0],
        [0,0,1, 0.1034],
        [0,0,0,1],
    ])
    # def twoD_rot_mat(theta):
    #     return np.array([
    #         [np.cos(theta), -np.sin(theta), 0, 0],
    #         [np.sin(theta),  np.cos(theta), 0, 0],
    #         [0, 0, 1, 0],
    #         [0, 0, 0, 1],
    #     ])

    output = np.eye(4)
    for i in range(7):
        output @= _get_Tmat(dh_parameters[i])
    output @= eef_T
    # output @= twoD_rot_mat(-np.pi)
    return output


if __name__ == '__main__':
    import pickle as pkl
    path = '/data3/raw_robot_data/coke_demos/demonstration_4/demo_4.pkl'
    with open(path, 'rb') as f:
        demos = pkl.load(f)
    # breakpoint()
    errors = []
    for i in range(len(demos['eef_pose'])):
        act_pose = demos['eef_pose'][i]
        fk_pose = franka_fk(demos['joint_pos'][i])
        diff = act_pose - fk_pose
        error = np.abs(diff).max()
        errors.append(error)
        # print('Error:', error)
        # print("diff:", diff)
        # print()

    # prints Max error: 0.0017159098693237257
    print('Max error:', max(errors))
