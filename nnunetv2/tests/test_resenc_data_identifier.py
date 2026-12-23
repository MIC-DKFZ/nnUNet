import unittest

from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import \
    ResEncUNetPlanner, nnUNetPlannerResEncL, nnUNetPlannerResEncM, nnUNetPlannerResEncXL


def _planner(cls, preprocessor_name='DefaultPreprocessor', overwrite_target_spacing=None, suppress_transpose=False):
    """Only what generate_data_identifier reads."""
    p = object.__new__(cls)
    p.plans_identifier = 'MyPlans'
    p.preprocessor_name = preprocessor_name
    p.overwrite_target_spacing = overwrite_target_spacing
    p.suppress_transpose = suppress_transpose
    return p


class TestResEncDataIdentifier(unittest.TestCase):
    planners = (ResEncUNetPlanner, nnUNetPlannerResEncM, nnUNetPlannerResEncL, nnUNetPlannerResEncXL)

    def test_shares_the_data_of_the_default_planner(self):
        for cls in self.planners:
            with self.subTest(planner=cls.__name__):
                p = _planner(cls)
                self.assertEqual(p.generate_data_identifier('2d'), 'nnUNetPlans_2d')
                self.assertEqual(p.generate_data_identifier('3d_fullres'), 'nnUNetPlans_3d_fullres')
                self.assertEqual(p.generate_data_identifier('3d_lowres'), 'MyPlans_3d_lowres')

    def test_own_folder_if_the_data_differs(self):
        # preprocessing deletes the folder first, so sharing it would replace the data of nnUNetPlans
        for cls in self.planners:
            for kwargs in ({'overwrite_target_spacing': [2., 2., 2.]}, {'preprocessor_name': 'MyPreprocessor'},
                           {'suppress_transpose': True}):
                for configuration in ('2d', '3d_fullres', '3d_lowres'):
                    with self.subTest(planner=cls.__name__, configuration=configuration, **kwargs):
                        self.assertEqual(_planner(cls, **kwargs).generate_data_identifier(configuration),
                                         'MyPlans_' + configuration)


if __name__ == '__main__':
    unittest.main()
