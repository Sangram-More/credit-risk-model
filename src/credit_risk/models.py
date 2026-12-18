"""The two models, wrapped so both are used the same way: model.predict(X) -> raw PD."""

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

from credit_risk.calibrate import to_grade
from credit_risk.config import CONFIG
from credit_risk.features import CATEGORIES, FEATURES, MONOTONE, get_X


class Scorecard:
    """Baseline: bin each feature, replace bins by Weight of Evidence, logistic regression."""

    def fit(self, X, y):
        # Imported here so the app, which only loads the LightGBM champion, can skip optbinning
        from optbinning import BinningProcess

        self.binning = BinningProcess(
            variable_names=FEATURES,
            categorical_variables=list(CATEGORIES),
            selection_criteria={"iv": {"min": CONFIG["min_iv"]}},
        )
        self.binning.fit(X.astype({c: str for c in CATEGORIES}), y)
        self.features = list(self.binning.get_support(names=True))

        # WoE is high for safe bins, so every coefficient should be negative.
        # A positive one means the feature only repeats others: drop the worst and refit.
        woe = self._woe(X)
        while True:
            self.lr = LogisticRegression(max_iter=1000).fit(woe[self.features], y)
            worst = self.lr.coef_[0].argmax()
            if self.lr.coef_[0][worst] < 0:
                return self
            self.features.pop(worst)

    def _woe(self, X):
        X = X.astype({c: str for c in CATEGORIES})
        # "empirical": a missing value gets the WoE actually seen for missing values
        return self.binning.transform(X, metric="woe", metric_missing="empirical")

    def predict(self, X):
        return self.lr.predict_proba(self._woe(X)[self.features])[:, 1]


class Booster:
    """Challenger: LightGBM that must respect the directions in features.MONOTONE."""

    def __init__(self, params=None, n_trees=500):
        self.params = params or {}
        self.n_trees = n_trees

    def fit(self, X, y, valid=None):
        """With valid=(X, y), stop adding trees once the validation AUC stops improving."""
        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_trees,
            monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES],
            random_state=CONFIG["seed"],
            n_jobs=4,
            verbose=-1,
            **self.params,
        )
        if valid is None:
            self.model.fit(X, y)
        else:
            stop = lgb.early_stopping(50, first_metric_only=True, verbose=False)
            self.model.fit(X, y, eval_set=[valid], eval_metric="auc", callbacks=[stop])
            self.n_trees = self.model.best_iteration_
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


class CreditModel:
    """A fitted model plus everything needed to use it: calibrator, grades, LGD, dates."""

    def __init__(self, model, calibrator, cuts, cutoff, lgd, train_end):
        self.model = model
        self.calibrator = calibrator
        self.cuts = cuts  # PD cut points between grades
        self.cutoff = cutoff  # decline at or above this PD
        self.lgd = lgd
        self.train_end = train_end  # last issue month used anywhere in training

    def pd(self, df):
        return self.calibrator.predict(self.model.predict(get_X(df)))

    def grade(self, pd_values):
        return to_grade(pd_values, self.cuts)
