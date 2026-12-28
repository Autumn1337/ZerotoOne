import pytest


@pytest.fixture
def small_config():
    from zerotoone.model import ModelConfig

    return ModelConfig(
        16,
        2,
        2,
        1,
        32,
        vocab_size=128,
        head_dim=8,
        sliding_window=3,
        local_global_ratio=1,
        use_moe=True,
        n_active_experts=2,
        n_routed_experts=5,
        d_ff_expert=8,
        d_ff_shared=8,
        moe_seq_aux_loss_coeff=0.2,
    )
