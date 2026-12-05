import numpy as np

from finance_project.agents.dqn import DQNConfig, TrainingEnv, load, make_model, policy_grid, train
from finance_project.env.mm_env import MarketMakingEnv
from finance_project.eval.evaluate import evaluate, load_seeds

PETIT = dict(total_timesteps=600, learning_starts=200, buffer_size=1000, batch_size=32,
             val_every=300, val_seeds=[1000])


def test_recompense_mise_a_l_echelle_seulement_a_l_entrainement():
    brut, ent = MarketMakingEnv(), TrainingEnv(MarketMakingEnv(), run_seed=0, reward_scale=1000)
    brut.reset(seed=100_000)
    ent.reset()  # première graine d'entraînement : 100000·(0+1) + 0
    for _ in range(50):
        _, r1, *_ = brut.step(4)
        _, r2, *_ = ent.step(4)
        assert np.isclose(r2, 1000 * r1)


def test_graines_entrainement_hors_test_et_validation():
    env = TrainingEnv(MarketMakingEnv(T=5), run_seed=2, reward_scale=1)
    utilisees = set()
    for _ in range(50):
        env.reset()
        utilisees.add(100_000 * 3 + env.i - 1)
    assert not utilisees & set(load_seeds("test")) and not utilisees & set(load_seeds("validation"))


def test_entrainement_court_et_evaluation(tmp_path):
    model, hist = train(DQNConfig(**PETIT), run_seed=0)
    assert hist["steps"] == [300, 600] and len(hist["val_reward"]) == 2
    model.save(tmp_path / "m.zip")
    m = evaluate(load(tmp_path / "m.zip"), MarketMakingEnv(T=50), [10000, 10001])
    assert m["n_episodes"] == 2


def test_meme_graine_meme_modele():
    a, _ = train(DQNConfig(**PETIT), run_seed=1)
    b, _ = train(DQNConfig(**PETIT), run_seed=1)
    obs = np.random.default_rng(0).uniform(-1, 1, size=(20, 5)).astype(np.float32)
    assert np.array_equal(a.predict(obs, deterministic=True)[0], b.predict(obs, deterministic=True)[0])


def test_carte_de_politique():
    g = policy_grid(make_model(DQNConfig(**PETIT), run_seed=0))
    assert g.shape == (21, 11) and g.min() >= 0 and g.max() <= 9


def test_chargement_lit_les_poids_en_memoire(tmp_path, monkeypatch):
    """Régression macOS : torch.load ne doit recevoir que des BytesIO, pas le flux du zip."""
    import io
    import torch
    model = make_model(DQNConfig(**PETIT), run_seed=0)
    model.save(tmp_path / "m.zip")
    recu, original = [], torch.load

    def espion(f, *a, **k):
        recu.append(type(f))
        return original(f, *a, **k)

    monkeypatch.setattr(torch, "load", espion)
    load(tmp_path / "m.zip")
    assert recu and all(t is io.BytesIO for t in recu)
    assert torch.load is espion  # la fonction d'origine (ici l'espion) est restaurée
