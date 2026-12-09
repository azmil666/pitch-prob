import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from src.config import FINISHED_MATCHES_PATH, MODEL_PATH, ensure_dirs

ensure_dirs()


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _data_hash(df: pd.DataFrame) -> str:
    columns = [
        column
        for column in ("date", "home_team", "away_team", "home_goals", "away_goals")
        if column in df.columns
    ]
    encoded = pd.util.hash_pandas_object(df[columns], index=False).to_numpy()
    return hashlib.sha256(encoded.tobytes()).hexdigest()[:16]


class DixonColesModel:
    # Weak prior used when a club has no top-flight history in the training data.
    # Promoted sides typically attack below league average and concede above it.
    DEFAULT_PROMOTED_PRIOR = {"attack": -0.20, "defense": 0.20}

    def __init__(self, xi: float = 0.0018, reg_strength: float = 1.5, max_goals: int = 8):
        """
        xi: Time-decay rate (in days^-1). ~0.0018 gives a half-life of ~385 days.
        reg_strength: L2 Gaussian prior penalty to prevent small-sample overfitting on newly promoted clubs.
        max_goals: Grid size for exact scoreline probability matrix (0..max_goals).
        """
        self.xi = xi
        self.reg_strength = reg_strength
        self.max_goals = max_goals
        self.params_: dict = {}
        self.teams_: list[str] = []
        self.promoted_prior_ = dict(self.DEFAULT_PROMOTED_PRIOR)
        self.diagnostics_: dict = {}
        self.provenance_: dict = {}
        self.rating_std_: dict = {}

    @staticmethod
    def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
        """Dixon-Coles low-score correlation adjustment."""
        if x == 0 and y == 0:
            return 1.0 - (lam * mu * rho)
        elif x == 0 and y == 1:
            return 1.0 + (lam * rho)
        elif x == 1 and y == 0:
            return 1.0 + (mu * rho)
        elif x == 1 and y == 1:
            return 1.0 - rho
        return 1.0

    def fit(
        self,
        df: pd.DataFrame,
        ref_date: pd.Timestamp | None = None,
        strict: bool = True,
        n_restarts: int = 3,
    ):
        """Fit the Dixon-Coles model.

        Multiple SLSQP restarts are attempted; the best converged result is
        kept. With ``strict=True`` (the default) a fit that never converges
        raises instead of silently serving unoptimised parameters.
        """
        required = {"date", "home_team", "away_team", "home_goals", "away_goals"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"fit() is missing required columns: {sorted(missing)}")

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df = df.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
        if "status" in df.columns:
            df = df[df["status"] == "FINISHED"]
        if df.empty:
            raise ValueError("fit() received no usable finished matches")

        df = df.sort_values("date").reset_index(drop=True)
        if ref_date is None:
            ref_date = df["date"].max()
        else:
            ref_date = pd.Timestamp(ref_date)
            if ref_date.tzinfo is None:
                ref_date = ref_date.tz_localize("UTC")
            ref_date = ref_date.tz_convert("UTC")

        self.teams_ = sorted(set(df["home_team"]).union(set(df["away_team"])))
        n_teams = len(self.teams_)
        team_idx = {team: i for i, team in enumerate(self.teams_)}

        home_i = df["home_team"].map(team_idx).to_numpy()
        away_i = df["away_team"].map(team_idx).to_numpy()
        h_goals = df["home_goals"].astype(int).to_numpy()
        a_goals = df["away_goals"].astype(int).to_numpy()

        days_ago = (ref_date - df["date"]).dt.total_seconds() / 86400.0
        weights = np.exp(-self.xi * np.maximum(days_ago.to_numpy(), 0))

        # Parameter vector: [attack_0..n-1, defense_0..n-1, home_adv, rho]
        x0 = np.concatenate([np.zeros(n_teams), np.zeros(n_teams), [0.20, -0.08]])

        def neg_log_likelihood(params):
            attack = params[:n_teams]
            defense = params[n_teams : 2 * n_teams]
            home_adv = params[-2]
            rho = params[-1]

            lam = np.exp(attack[home_i] + defense[away_i] + home_adv)
            mu = np.exp(attack[away_i] + defense[home_i])

            tau = np.ones_like(lam)
            m00 = (h_goals == 0) & (a_goals == 0)
            m01 = (h_goals == 0) & (a_goals == 1)
            m10 = (h_goals == 1) & (a_goals == 0)
            m11 = (h_goals == 1) & (a_goals == 1)

            tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
            tau[m01] = 1.0 + lam[m01] * rho
            tau[m10] = 1.0 + mu[m10] * rho
            tau[m11] = 1.0 - rho

            if np.any(tau <= 1e-6):
                return 1e12

            log_lik = (
                np.log(tau)
                + poisson.logpmf(h_goals, lam)
                + poisson.logpmf(a_goals, mu)
            )
            # L2 shrinkage prior prevents promoted clubs with few matches from taking extreme values
            l2_penalty = self.reg_strength * (np.sum(attack**2) + np.sum(defense**2))
            return -np.sum(weights * log_lik) + l2_penalty

        constraints = [{"type": "eq", "fun": lambda p: np.mean(p[:n_teams])}]
        bounds = [(-3.0, 3.0)] * (2 * n_teams) + [(-1.5, 1.5), (-0.5, 0.5)]

        rng = np.random.default_rng(42)
        starts = [x0]
        for _ in range(max(n_restarts - 1, 0)):
            starts.append(x0 + rng.normal(0.0, 0.15, size=x0.shape))

        best_result = None
        attempts = []
        for start in starts:
            result = minimize(
                neg_log_likelihood,
                start,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-7},
            )
            attempts.append(
                {"success": bool(result.success), "message": str(result.message), "fun": float(result.fun)}
            )
            if best_result is None or (
                (result.success, -result.fun) > (best_result.success, -best_result.fun)
            ):
                best_result = result

        if best_result is None:
            raise RuntimeError("Dixon-Coles optimisation produced no result")

        if not best_result.success and strict:
            messages = "; ".join(f"{a['message']} (fun={a['fun']:.4g})" for a in attempts)
            raise RuntimeError(f"Dixon-Coles optimisation failed after {len(starts)} starts: {messages}")

        res = best_result

        attack = res.x[:n_teams]
        defense = res.x[n_teams : 2 * n_teams]
        self.params_ = {
            "attack": dict(zip(self.teams_, attack, strict=True)),
            "defense": dict(zip(self.teams_, defense, strict=True)),
            "home_adv": float(res.x[-2]),
            "rho": float(res.x[-1]),
        }
        self._estimate_promoted_prior(df, ref_date)
        try:
            self._estimate_rating_uncertainty(res.x, n_teams, home_i, away_i, weights)
        except (np.linalg.LinAlgError, ValueError):
            self.rating_std_ = {}
        self.diagnostics_ = {
            "success": bool(res.success),
            "message": str(res.message),
            "iterations": int(getattr(res, "nit", 0)),
            "objective": float(res.fun),
            "restarts": len(starts),
            "attempts": attempts,
            "n_matches": int(len(df)),
            "n_teams": int(n_teams),
        }
        self.provenance_ = {
            "fitted_at": datetime.now(UTC).isoformat(),
            "training_cutoff": ref_date.isoformat(),
            "n_matches": int(len(df)),
            "data_hash": _data_hash(df),
            "git_sha": _git_sha(),
            "xi": self.xi,
            "reg_strength": self.reg_strength,
            "max_goals": self.max_goals,
        }
        return self

    def _estimate_promoted_prior(self, df: pd.DataFrame, ref_date: pd.Timestamp) -> None:
        """Estimate a data-driven prior for clubs absent from the training set.

        Clubs whose first match appears within the last year are treated as
        promoted; their mean fitted ratings become the fallback for future
        promoted sides that have no top-flight history at prediction time.
        """
        first_match = (
            pd.concat(
                [
                    df[["home_team", "date"]].rename(columns={"home_team": "team"}),
                    df[["away_team", "date"]].rename(columns={"away_team": "team"}),
                ],
                ignore_index=True,
            )
            .groupby("team")["date"]
            .min()
        )
        promoted = [
            team
            for team, first_date in first_match.items()
            if (ref_date - first_date).days <= 365
        ]
        if promoted:
            self.promoted_prior_ = {
                "attack": float(np.mean([self.params_["attack"][team] for team in promoted])),
                "defense": float(np.mean([self.params_["defense"][team] for team in promoted])),
            }

    def _estimate_rating_uncertainty(
        self,
        res_x: np.ndarray,
        n_teams: int,
        home_i: np.ndarray,
        away_i: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        """Standard errors for attack/defense ratings via Poisson Fisher information.

        The observed Hessian of the Poisson likelihood is block-diagonal across
        the home and away linear predictors, so it can be assembled cheaply and
        inverted to give a principled (if slightly optimistic, because the
        low-score tau coupling is ignored) uncertainty band for each club.
        """
        attack = res_x[:n_teams]
        defense = res_x[n_teams : 2 * n_teams]
        home_adv = res_x[-2]
        lam = np.exp(attack[home_i] + defense[away_i] + home_adv)
        mu = np.exp(attack[away_i] + defense[home_i])

        size = 2 * n_teams + 1
        hessian = np.zeros((size, size))
        home_adv_idx = 2 * n_teams
        rows_home = np.stack(
            [home_i, n_teams + away_i, np.full_like(home_i, home_adv_idx)]
        )
        rows_away = np.stack(
            [away_i, n_teams + home_i, np.full_like(away_i, home_adv_idx)]
        )
        for rows, weights_goals in ((rows_home, weights * lam), (rows_away, weights * mu)):
            for a in range(3):
                for b in range(3):
                    np.add.at(hessian, (rows[a], rows[b]), weights_goals)
        rating_idx = np.arange(2 * n_teams)
        hessian[rating_idx, rating_idx] += 2.0 * self.reg_strength

        covariance = np.linalg.pinv(hessian)
        diag = np.clip(np.diag(covariance), 0.0, None)
        attack_se = np.sqrt(diag[:n_teams])
        defense_se = np.sqrt(diag[n_teams : 2 * n_teams])
        cross = covariance[np.arange(n_teams), n_teams + np.arange(n_teams)]
        net_var = np.clip(attack_se**2 + defense_se**2 - 2.0 * cross, 0.0, None)
        net_se = np.sqrt(net_var)

        self.rating_std_ = {
            "attack": dict(zip(self.teams_, attack_se, strict=True)),
            "defense": dict(zip(self.teams_, defense_se, strict=True)),
            "net": dict(zip(self.teams_, net_se, strict=True)),
            "method": "Poisson Fisher information (tau coupling ignored)",
        }

    def _team_rating(self, team: str) -> tuple[float, float, bool]:
        """Return (attack, defense, is_unknown) for a club."""
        if team in self.params_["attack"]:
            return self.params_["attack"][team], self.params_["defense"][team], False
        return (
            self.promoted_prior_["attack"],
            self.promoted_prior_["defense"],
            True,
        )

    def predict_match(self, home_team: str, away_team: str) -> dict:
        att_h, def_h, home_unknown = self._team_rating(home_team)
        att_a, def_a, away_unknown = self._team_rating(away_team)
        home_adv = self.params_["home_adv"]
        rho = self.params_["rho"]

        lam = float(np.exp(att_h + def_a + home_adv))
        mu = float(np.exp(att_a + def_h))

        g = np.arange(self.max_goals + 1)
        matrix = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))

        for x in (0, 1):
            for y in (0, 1):
                matrix[x, y] *= self._tau(x, y, lam, mu, rho)

        matrix /= matrix.sum()

        home_win = float(np.tril(matrix, -1).sum())
        draw = float(np.trace(matrix))
        away_win = float(np.triu(matrix, 1).sum())

        # Re-normalize 1X2 strictly to 1.0 to avoid floating-point drift
        total_1x2 = home_win + draw + away_win
        home_win /= total_1x2
        draw /= total_1x2
        away_win /= total_1x2

        flat_indices = np.argsort(matrix.ravel())[::-1][:5]
        top_scorelines = [
            {
                "score": f"{idx // (self.max_goals + 1)}-{idx % (self.max_goals + 1)}",
                "prob": float(matrix.ravel()[idx]),
            }
            for idx in flat_indices
        ]

        grid_h, grid_a = np.meshgrid(g, g, indexing="ij")
        over_2_5 = float(matrix[(grid_h + grid_a) > 2].sum())
        btts = float(matrix[(grid_h >= 1) & (grid_a >= 1)].sum())

        return {
            "home_team": home_team,
            "away_team": away_team,
            "xg_home": round(lam, 2),
            "xg_away": round(mu, 2),
            "home_unknown": home_unknown,
            "away_unknown": away_unknown,
            "probs": {
                "home_win": home_win,
                "draw": draw,
                "away_win": away_win,
            },
            "top_scorelines": top_scorelines,
            "over_2_5": over_2_5,
            "btts": btts,
            "matrix": matrix,
        }

    def save(self, path: Path = MODEL_PATH):
        payload = {
            "xi": self.xi,
            "reg_strength": self.reg_strength,
            "max_goals": self.max_goals,
            "params_": self.params_,
            "teams_": self.teams_,
            "promoted_prior_": self.promoted_prior_,
            "diagnostics_": self.diagnostics_,
            "provenance_": self.provenance_,
            "rating_std_": self.rating_std_,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "DixonColesModel":
        payload = joblib.load(path)
        model = cls(
            xi=payload["xi"],
            reg_strength=payload.get("reg_strength", 1.5),
            max_goals=payload["max_goals"],
        )
        model.params_ = payload["params_"]
        model.teams_ = payload["teams_"]
        model.promoted_prior_ = payload.get(
            "promoted_prior_", dict(cls.DEFAULT_PROMOTED_PRIOR)
        )
        model.diagnostics_ = payload.get("diagnostics_", {})
        model.provenance_ = payload.get("provenance_", {})
        model.rating_std_ = payload.get("rating_std_", {})
        return model


if __name__ == "__main__":
    df = pd.read_csv(FINISHED_MATCHES_PATH)
    model = DixonColesModel(xi=0.0018, reg_strength=1.5)
    model.fit(df)
    model.save()

    print(f"Fitted regularized Dixon-Coles | Home Adv: {model.params_['home_adv']:.3f} | Rho: {model.params_['rho']:.3f}")
    print(f"Diagnostics: {model.diagnostics_}")
    print(f"Provenance: {model.provenance_}")
    print("\nTop 5 Defenses (most negative = fewest goals conceded):")
    for team, val in sorted(model.params_["defense"].items(), key=lambda x: x[1])[:5]:
        print(f"  {team:<20} {val:+.4f}")