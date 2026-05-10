import unittest
from src.evaluation import classification_report, regression_report


class TestEvaluation(unittest.TestCase):
    def test_classification_report(self):
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]
        report = classification_report(y_true, y_pred)

        self.assertAlmostEqual(report['accuracy'], 0.75)
        self.assertAlmostEqual(report['precision'], 1.0)
        self.assertAlmostEqual(report['recall'], 0.5)

    def test_regression_report(self):
        y_true = [1.0, 2.0, 3.0]
        y_pred = [1.0, 2.5, 2.0]
        report = regression_report(y_true, y_pred)

        self.assertAlmostEqual(report['rmse'], ((0.0**2 + 0.5**2 + (-1.0)**2) / 3) ** 0.5)
        self.assertAlmostEqual(report['r2'], 0.375)


if __name__ == '__main__':
    unittest.main()
