"""Dual-arm inverse kinematics solver for OpenArm using CasADi + Pinocchio.

Adapted from 部署-代码/teleop/robot_control/robot_arm_ik.py
"""

import casadi
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin

from .utils import WeightedMovingFilter


class OpenArmIK:
    """CasADi-based dual-arm IK solver for the OpenArm bimanual robot.

    Solves for 14 joint angles (7 per arm) given left/right wrist target poses.
    Finger joints are locked during IK.
    """

    def __init__(self, urdf_path: str, mesh_dir: str = None):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        if mesh_dir is None:
            from pathlib import Path
            mesh_dir = str(Path(urdf_path).parent / "meshes")

        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, mesh_dir)

        self.mixed_jointsToLockIDs = [
            "openarm_left_finger_joint1",
            "openarm_left_finger_joint2",
            "openarm_right_finger_joint1",
            "openarm_right_finger_joint2",
        ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0.0] * self.robot.model.nq),
        )

        # Add end-effector frames
        self.reduced_robot.model.addFrame(
            pin.Frame(
                'L_ee',
                self.reduced_robot.model.getJointId('openarm_left_joint7'),
                pin.SE3(np.eye(3), np.array([0., 0, 0.05]).T),
                pin.FrameType.OP_FRAME,
            )
        )
        self.reduced_robot.model.addFrame(
            pin.Frame(
                'R_ee',
                self.reduced_robot.model.getJointId('openarm_right_joint7'),
                pin.SE3(np.eye(3), np.array([0., 0, 0.05]).T),
                pin.FrameType.OP_FRAME,
            )
        )

        # CasADi symbolic model
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3, 3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3, 3],
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(
                        self.cdata.oMf[self.L_hand_id].rotation
                        @ self.cTf_l[:3, :3].T
                    ),
                    cpin.log3(
                        self.cdata.oMf[self.R_hand_id].rotation
                        @ self.cTf_r[:3, :3].T
                    ),
                )
            ],
        )

        # Optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(
            self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r)
        )
        self.rotation_cost = casadi.sumsqr(
            self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r)
        )
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        self.opti.subject_to(
            self.opti.bounded(
                self.reduced_robot.model.lowerPositionLimit,
                self.var_q,
                self.reduced_robot.model.upperPositionLimit,
            )
        )
        self.opti.minimize(
            50 * self.translational_cost
            + self.rotation_cost
            + 0.02 * self.regularization_cost
            + 0.1 * self.smooth_cost
        )

        opts = {
            'ipopt': {
                'print_level': 0,
                'max_iter': 50,
                'tol': 1e-6,
            },
            'print_time': False,
            'calc_lam_p': False,
        }
        self.opti.solver("ipopt", opts)

        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(
            np.array([0.4, 0.3, 0.2, 0.1]), 14
        )

    def scale_arms(self, human_left_pose, human_right_pose,
                   human_arm_length=0.52, robot_arm_length=0.62):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    def solve_ik(self, left_wrist, right_wrist,
                 current_lr_arm_motor_q=None, current_lr_arm_motor_dq=None):
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data)

        try:
            sol = self.opti.solve()
            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(
                self.reduced_robot.model, self.reduced_robot.data,
                sol_q, v, np.zeros(self.reduced_robot.model.nv),
            )

            # Joint limits clipping
            sol_q[0] = np.clip(sol_q[0], np.radians(-90), np.radians(0))
            sol_q[0 + 7] = np.clip(sol_q[0 + 7], np.radians(0), np.radians(90))
            sol_q[1] = np.clip(sol_q[1], np.radians(-90), np.radians(0))
            sol_q[1 + 7] = np.clip(sol_q[1 + 7], np.radians(0), np.radians(90))
            sol_q[2] = np.clip(sol_q[2], np.radians(-90), np.radians(90))
            sol_q[2 + 7] = np.clip(sol_q[2 + 7], np.radians(-90), np.radians(90))
            sol_q[3] = np.clip(sol_q[3], np.radians(0), np.radians(90))
            sol_q[3 + 7] = np.clip(sol_q[3 + 7], np.radians(0), np.radians(90))
            sol_q[4] = np.clip(sol_q[4], np.radians(-90), np.radians(90))
            sol_q[4 + 7] = np.clip(sol_q[4 + 7], np.radians(-90), np.radians(90))

            # Lock wrist joints
            sol_q[5] = 0
            sol_q[6] = 0
            sol_q[5 + 7] = 0
            sol_q[6 + 7] = 0

            return sol_q, sol_tauff

        except Exception as e:
            # Fallback: use debug value or current motor state
            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            if current_lr_arm_motor_q is not None:
                return current_lr_arm_motor_q, np.zeros(
                    self.reduced_robot.model.nv
                )

            sol_tauff = pin.rnea(
                self.reduced_robot.model, self.reduced_robot.data,
                sol_q, v, np.zeros(self.reduced_robot.model.nv),
            )
            return sol_q, sol_tauff
