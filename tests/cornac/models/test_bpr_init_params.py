import unittest

import numpy as np

from cornac.data import Dataset, PurchaseViewDataset
from cornac.models import BPR, MMMF, VEBPR, WBPR


class TestBPRInitParams(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        data = [
            (str(u), str(i), 1.0)
            for u in range(20)
            for i in rng.choice(30, 5, replace=False)
        ]
        self.train_set = Dataset.from_uir(data, seed=0)
        self.init_params = {
            "U": rng.uniform(-0.1, 0.1, (self.train_set.num_users, 5)).astype(np.float32),
            "V": rng.uniform(-0.1, 0.1, (self.train_set.num_items, 5)).astype(np.float32),
            "Bi": np.zeros(self.train_set.num_items, dtype=np.float32),
        }

    def _model(self, cls, init_params):
        return cls(k=5, max_iter=3, num_threads=1, seed=1, verbose=False, init_params=init_params)

    def test_fit_leaves_given_arrays_unchanged(self):
        for cls in (BPR, WBPR):
            given = {name: value.copy() for name, value in self.init_params.items()}
            model = self._model(cls, given).fit(self.train_set)
            for name, original in self.init_params.items():
                np.testing.assert_array_equal(given[name], original)
                np.testing.assert_array_equal(model.init_params[name], original)
            self.assertFalse(np.array_equal(model.u_factors, self.init_params["U"]))
            self.assertFalse(np.array_equal(model.i_factors, self.init_params["V"]))

    def test_clone_after_fit_starts_from_the_given_values(self):
        given = {name: value.copy() for name, value in self.init_params.items()}
        model = self._model(BPR, given).fit(self.train_set)
        clone = model.clone()
        np.testing.assert_array_equal(clone.u_factors, self.init_params["U"])
        np.testing.assert_array_equal(clone.i_factors, self.init_params["V"])
        np.testing.assert_array_equal(clone.i_biases, self.init_params["Bi"])

    def test_missing_params_are_still_random(self):
        model = self._model(BPR, {}).fit(self.train_set)
        self.assertEqual(model.u_factors.shape, (self.train_set.num_users, 5))

    def test_float64_params_keep_their_type(self):
        rng = np.random.RandomState(0)
        # 1 + 1e-10 is 1 in float32
        params = {name: rng.uniform(size=x.shape) for name, x in self.init_params.items()}
        params["U"][0, 0] = 1 + 1e-10

        for cls in (BPR, WBPR, MMMF):
            for names in (("U", "V", "Bi"), ("U", "V"), ("U",)):
                given = {name: params[name].copy(order="F") for name in names}
                model = self._model(cls, given)
                self.assertEqual(model.u_factors[0, 0], 1 + 1e-10)
                model.fit(self.train_set)
                for x in (model.u_factors, model.i_factors, model.i_biases, model.score(0)):
                    self.assertEqual(x.dtype, np.float64)
                for name in names:
                    np.testing.assert_array_equal(given[name], params[name])

        data = [(u, i, 1.0) for (u, i, _) in zip(*self.train_set.uir_tuple)]
        train_set = PurchaseViewDataset.build(data, data)
        for names in (("U", "V"), ("U",)):
            model = self._model(VEBPR, {name: params[name] for name in names})
            self.assertEqual(model.u_factor[0, 0], 1 + 1e-10)
            model.fit(train_set)
            for x in (model.u_factor, model.i_factor, model.score(0)):
                self.assertEqual(x.dtype, np.float64)

    def test_other_params_train_in_float32(self):
        mixed = dict(self.init_params, V=self.init_params["V"].astype(np.float64))
        for init_params in ({}, self.init_params, mixed):
            model = self._model(BPR, init_params).fit(self.train_set)
            for x in (model.u_factors, model.i_factors, model.i_biases):
                self.assertEqual(x.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
