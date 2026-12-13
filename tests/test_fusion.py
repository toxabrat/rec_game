"""Run against both catalogs in isolated Python processes, with no ML downloads."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FusionTest(unittest.TestCase):
    def test_both_catalogs(self):
        for catalog in ("yandex", "steam"):
            with self.subTest(catalog=catalog), tempfile.TemporaryDirectory() as tmp:
                subprocess.run([sys.executable, "-B", __file__], check=True, cwd=ROOT, env={
                    **os.environ, "PLAYDECK_CATALOG": catalog,
                    "PLAYDECK_DB": str(Path(tmp) / "test.sqlite3")})


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from contextlib import closing
    from werkzeug.test import Client
    from server import Application
    from backend.bandit.fusion import production_model
    import numpy as np
    from backend import storage
    from backend.bandit import game_bandit_late_fusion as lf
    from backend.bandit.fusion import BLEND, SHARE, FusionDeck, Weights, STEAM
    from backend.catalog import ENGINE
    from experiments.cases import evaluation

    for bad in ((0,0,0), (-1,1,1), (float("nan"),1,1), (0,float("inf"),1)):
        try:
            Weights(*bad)
        except ValueError:
            continue
        raise AssertionError("Invalid weight accepted")
    raw = FusionDeck(ENGINE)
    hybrid = FusionDeck(ENGINE, BLEND, SHARE)
    off = FusionDeck(ENGINE, Weights(.7,.3,0))
    assert raw.frames == (979 if STEAM else 42)
    assert raw.info()["beta"] == 0 and raw.info()["encoder"] == lf.MODEL
    assert raw.info()["visual_encoder"] == lf.VISUAL_MODEL
    assert all(m.valid.all() for m in raw.modalities)
    assert all(m.name != "visual" for m in off.modalities)
    assert not any(name in sys.modules for name in ("torch", "transformers", "sentence_transformers"))
    # The default application and the offline evaluation must use the SAME model.
    live = Application()
    client = Client(live)
    current = production_model(ENGINE)
    meta = client.get("/api/model").json
    assert meta == current.info()
    assert meta["method"] == "bandit_plus" and meta["images"] == raw.frames
    assert meta["catalog"] == ("steam" if STEAM else "yandex")
    assert meta["tuning"]["tags"] > 0 and meta["tuning"]["variety"] > 0
    assert meta["fusion_share"] * meta["weights"]["visual"] == .2
    assert (current.popular.any() if STEAM else not current.popular.any())
    assert meta["encoder"] == lf.MODEL and meta["visual_encoder"] == lf.VISUAL_MODEL
    assert meta["weights"] == {"visual": 1.0}
    assert [m.name for m in current.fusion.modalities] == ["visual"]
    assert current.engine.X.shape[1] == 384 + ENGINE.G.shape[1]
    text_only = production_model(ENGINE, visual_share=0)
    assert text_only.engine.encoder == lf.MODEL and text_only.fusion is None
    np.testing.assert_allclose(current.sim, .8 * text_only.sim + .2 * current.fusion.similarity())
    assert not np.allclose(text_only.sim, current.sim)
    assert current.rank([], {}, set(ENGINE.ids))[0] == ENGINE.ids
    visual_changes = False
    click_changes = False
    changed = False
    for _, genres, events, pool, _ in evaluation(STEAM):
        reactions = dict(reversed(events))
        recent = list(reactions)[:2]
        n = len(reactions)
        kwargs = dict(recent=recent, answered=n)
        actual = live.adaptive.rank(genres, reactions, pool, **kwargs)[0]
        assert actual == current.rank(genres, reactions, pool, **kwargs)[0]
        assert len(actual) == len(pool) and set(actual) == pool
        visual_changes |= actual[:5] != text_only.rank(genres, reactions, pool, **kwargs)[0][:5]
        skipped = next(k for k, action in reactions.items() if action == "skip")
        assert actual == current.rank(genres, reactions, pool, click_weights={skipped:.12}, **kwargs)[0]
        clicks = {skipped: .08}
        by_click = current.rank([], {}, pool, click_weights=clicks)[0]
        click_changes |= by_click[:5] != text_only.rank([], {}, pool, click_weights=clicks)[0][:5]
        # A click alone should be ranked by the same combined similarity as the feed.
        affinity = np.maximum(0, current.sim[:, ENGINE.index[skipped]])
        assert by_click == [ENGINE.ids[j] for j in np.argsort(-affinity, kind="stable") if ENGINE.ids[j] in pool]
        expected = [ENGINE.ids[i] for i in raw.profile(genres, reactions).ranking() if ENGINE.ids[i] in pool]
        assert expected == raw.rank(genres, reactions, pool)[0]
        changed |= expected != off.rank(genres, reactions, pool)[0]
        result = hybrid.rank(genres, reactions, pool, recent=recent, answered=n)[0]
        base = hybrid.original(genres, reactions, pool, recent, n)
        assert len(result) == len(set(result)) and set(result) == pool
        assert all(a + 1e-10 >= b for a,b in zip(hybrid.diversity(result[:5]), hybrid.diversity(base[:5])))
        assert hybrid.rank(genres, reactions, pool, current=result[-1])[0][0] == result[-1]
    assert changed and visual_changes and click_changes
    for model in (raw, hybrid, current):
        assert model.rank([], {}, set())[0] == []
        assert model.rank([], {}, set(ENGINE.ids))[0] == ENGINE.ids
        assert set(model.rank([], {ENGINE.ids[0]: "like"}, set(ENGINE.ids))[0]) == set(ENGINE.ids)
    with closing(storage.connect()) as db:
        storage.initialize()
        with db:
            profile, _ = storage.guest(db)
            db.execute("UPDATE profiles SET configured=1 WHERE id=?", (profile,))
            a = storage.draw_card(db, profile, hybrid)
            game = a["current"]
            assert storage.draw_card(db, profile, hybrid)["current"] == game
            db.execute("INSERT INTO reactions(profile,game,kind,lane) VALUES(?,?,?,?)", (profile,game,"like","feed"))
            db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
            b = storage.draw_card(db, profile, hybrid)
            assert b["current"] != game and game not in b["feed"]
            assert b["reactions"][game] == "like"
            db.executemany("INSERT OR IGNORE INTO seen VALUES(?,?)", [(profile,g) for g in ENGINE.ids])
            db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
            c = storage.draw_card(db, profile, hybrid)
            assert c["roundStarted"] and c["current"] and c["reactions"][game] == "like"
