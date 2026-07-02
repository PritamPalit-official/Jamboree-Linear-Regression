import unittest

def validate_scores(gre_score, toefl_score, cgpa):
    """Reflected logic: Validates if scores are within valid ranges."""
    gre_valid = 260 <= gre_score <= 340
    toefl_valid = 0 <= toefl_score <= 120
    cgpa_valid = 0.0 <= cgpa <= 10.0
    return gre_valid and toefl_valid and cgpa_valid

def predict_admit_chance_dummy(gre, toefl, cgpa, research):
    """A simple linear combination baseline matching the direction of OLS coefficients."""
    chance = (gre - 290) * 0.002 + (toefl - 90) * 0.003 + (cgpa - 7.0) * 0.12 + research * 0.02 + 0.4
    return min(1.0, max(0.0, chance))

class TestJamboreePipeline(unittest.TestCase):
    def test_score_validation(self):
        self.assertTrue(validate_scores(320, 110, 8.5))
        self.assertFalse(validate_scores(350, 110, 8.5)) # GRE out of range
        self.assertFalse(validate_scores(320, 130, 8.5)) # TOEFL out of range
        self.assertFalse(validate_scores(320, 110, 11.0)) # CGPA out of range

    def test_predict_chance_bounds(self):
        chance = predict_admit_chance_dummy(340, 120, 9.8, 1)
        self.assertTrue(0.0 <= chance <= 1.0)
        
        chance_low = predict_admit_chance_dummy(260, 80, 5.0, 0)
        self.assertTrue(0.0 <= chance_low <= 1.0)

if __name__ == '__main__':
    unittest.main()
