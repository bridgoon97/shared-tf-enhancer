"""可嵌入现有训练脚本的 V9/V10 TriMic 单步示例：支持分频段双目标、可选堵孔增强与活跃区 SNR 门控。"""
import inspect
import torch


def _reject_bn_padding(inputs, lengths):
    if lengths is not None:
        valid = torch.as_tensor(lengths, device=inputs.device)
        if valid.shape != (inputs.shape[0],) or bool((valid != inputs.shape[-1]).any()):
            raise ValueError("训练模式BN不屏蔽padding，请裁成相同有效帧数")


def _call_criterion(
    criterion, prediction, target, lengths, normalization_scale, ff_snr_db, gate_noisy, target_high
):
    params = inspect.signature(criterion.forward).parameters
    kwargs = {}
    if "ff_snr_db" in params and ff_snr_db is not None:
        kwargs["ff_snr_db"] = ff_snr_db
    if gate_noisy is not None:
        if "gate_noisy" in params:
            kwargs["gate_noisy"] = gate_noisy
        elif "ff_noisy" in params:
            kwargs["ff_noisy"] = gate_noisy
    if "target_high" in params and target_high is not None:
        kwargs["target_high"] = target_high
    return criterion(prediction, target, lengths, normalization_scale, **kwargs)


def _resolve_gate_mic_index(model, target_high, gate_mic_index):
    if gate_mic_index is not None:
        return gate_mic_index
    # 分频段双目标默认 target=S_FB（通道 1），门控通道自动切至 FB（1）；单目标沿用 reference_mic（0=FF）。
    if target_high is not None:
        high_mics = getattr(getattr(model, "config", None), "high_mic_indices", (0, 1))
        return high_mics[1] if len(high_mics) >= 2 else 1
    return getattr(getattr(model, "config", None), "reference_mic", 0)


def train_step(
    model,
    optimizer,
    criterion,
    inputs,
    target,
    lengths=None,
    normalization_scale=None,
    max_grad_norm=5.0,
    ff_snr_db=None,
    augmentor=None,
    generator=None,
    target_high=None,
    gate_mic_index=None,
):
    """inputs=[B,M,2,256,T]，target=[B,2,256,T]（单目标为 S_FF；分频段模式为 S_FB 且 target_high=S_FF）。"""
    _reject_bn_padding(inputs, lengths)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    aug_inputs = augmentor(inputs, generator=generator) if augmentor is not None else inputs
    prediction, _ = model(aug_inputs)

    need_gate = bool(getattr(getattr(criterion, "config", None), "snr_gate_enabled", False))
    gate_idx = _resolve_gate_mic_index(model, target_high, gate_mic_index)
    gate_noisy = aug_inputs[:, gate_idx] if (need_gate and ff_snr_db is None) else None
    loss, parts = _call_criterion(
        criterion, prediction, target, lengths, normalization_scale, ff_snr_db, gate_noisy, target_high
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("训练损失非有限，未更新参数")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "总损失": loss.detach().item(),
        "裁剪前梯度范数": norm.detach().item(),
        **{key: value.item() for key, value in parts.items()},
    }


def train_step_gan(
    model,
    optimizer_g,
    criterion_rec,
    gan_loss,
    optimizer_d,
    inputs,
    target,
    lengths=None,
    normalization_scale=None,
    max_grad_norm=5.0,
    max_grad_norm_d=5.0,
    update_discriminator=True,
    ff_snr_db=None,
    augmentor=None,
    generator=None,
    target_high=None,
    gate_mic_index=None,
):
    """阶段2判别器微调单步：重建损失 + 静音门控 MPD/MRD 对抗与特征匹配损失。"""
    _reject_bn_padding(inputs, lengths)
    model.train()
    gan_loss.train()

    aug_inputs = augmentor(inputs, generator=generator) if augmentor is not None else inputs
    prediction, _ = model(aug_inputs)

    d_loss_val = 0.0
    d_norm_val = 0.0
    if update_discriminator:
        optimizer_d.zero_grad(set_to_none=True)
        pred_wav_d, target_wav_d = gan_loss.spectra_to_waveforms(prediction.detach(), target)
        d_loss, d_parts = gan_loss.discriminator_loss(pred_wav_d, target_wav_d)
        if d_parts["有效语音样本数"].item() > 0:
            if not torch.isfinite(d_loss):
                raise FloatingPointError("判别器损失非有限，未更新参数")
            d_loss.backward()
            d_norm = torch.nn.utils.clip_grad_norm_(
                gan_loss.parameters(), max_grad_norm_d, error_if_nonfinite=True,
            )
            optimizer_d.step()
            d_loss_val = d_loss.detach().item()
            d_norm_val = d_norm.detach().item()

    d_params = list(gan_loss.parameters())
    prev_req = [p.requires_grad for p in d_params]
    try:
        for p in d_params:
            p.requires_grad_(False)
        optimizer_g.zero_grad(set_to_none=True)
        need_gate = bool(getattr(getattr(criterion_rec, "config", None), "snr_gate_enabled", False))
        gate_idx = _resolve_gate_mic_index(model, target_high, gate_mic_index)
        gate_noisy = aug_inputs[:, gate_idx] if (need_gate and ff_snr_db is None) else None
        rec_loss, rec_parts = _call_criterion(
            criterion_rec, prediction, target, lengths, normalization_scale, ff_snr_db, gate_noisy, target_high
        )
        pred_wav, target_wav = gan_loss.spectra_to_waveforms(prediction, target)
        g_gan_loss, gan_parts = gan_loss.generator_loss(pred_wav, target_wav)
        total_g = rec_loss + g_gan_loss
        if not torch.isfinite(total_g):
            raise FloatingPointError("生成器总损失非有限，未更新参数")
        total_g.backward()
        g_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True,
        )
        optimizer_g.step()
    finally:
        for p, flag in zip(d_params, prev_req):
            p.requires_grad_(flag)

    return {
        "生成器总损失": total_g.detach().item(),
        "重建损失": rec_loss.detach().item(),
        "GAN生成损失": g_gan_loss.detach().item(),
        "判别器损失": d_loss_val,
        "生成器梯度范数": g_norm.detach().item(),
        "判别器梯度范数": d_norm_val,
        **{key: value.item() for key, value in rec_parts.items()},
        **{key: value.item() for key, value in gan_parts.items()},
    }
