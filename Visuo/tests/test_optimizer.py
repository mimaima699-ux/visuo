import numpy as np

from visuo.optimizer import OptimizerConfig, PoseOptimizer, exp_se3, log_se3, welsch


class SphereSDF:
    def query(self, points):
        return np.linalg.norm(points, axis=1) - .05


def test_se3_exp_log_roundtrip():
    twist = np.array([.02, -.03, .01, .2, -.1, .3])
    np.testing.assert_allclose(log_se3(exp_se3(twist)), twist, atol=1e-12)


def test_welsch_saturates():
    assert 0 < welsch(.1, 1) < .1
    assert welsch(100, 1) <= 1


def test_contact_and_penetration_are_complementary():
    optimizer = PoseOptimizer(SphereSDF())
    pose = np.eye(4)
    visual = pose.copy()
    pad = [np.array([[.06, 0, 0]])]
    _, tactile, penetration = optimizer.factor_residuals(pose, visual, [1], pad)
    np.testing.assert_allclose(tactile, [.01])
    np.testing.assert_allclose(penetration, [0])
    _, tactile, penetration = optimizer.factor_residuals(pose, visual, [0], [np.array([[.04, 0, 0]])])
    np.testing.assert_allclose(tactile, [0])
    np.testing.assert_allclose(penetration, [-.01])


def test_contact_reduces_gap_when_visual_weight_is_small():
    config = OptimizerConfig.simulation(weight_visual=.001, weight_tactile=1,
                                        weight_penetration=1, max_iterations=20)
    optimizer = PoseOptimizer(SphereSDF(), config)
    visual = np.eye(4)
    pad = [np.array([[.06, 0, 0]])]
    result = optimizer.optimize(visual, [1], pad)
    assert result.final_cost < result.initial_cost
    assert result.pose[0, 3] > 0
