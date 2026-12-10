"""可嵌入现有训练脚本的单步示例。支持 5D 复谱 [B,M,2,256,T] 与分频三输入。"""
import torch


def _reject_bn_padding(inputs, lengths):
    if lengths is not None:
        valid = torch.as_tensor(lengths, device=inputs.device)
        if valid.shape != (inputs.shape[0],) or bool((valid != inputs.shape[-1]).any()):
            raise ValueError("训练模式 BN 不屏蔽 padding，请裁成相同有效帧数")


def train_step(
    model,
    optimizer,
    criterion,
    inputs,
    target,
    lengths=None,
    normalization_scale=None,
    max_grad_norm=5.0,
    high_mag=None,
    high_ref_phase=None,
    mag_mode="exact",
):
    """inputs 为 5D [B,M,2,256,T] 或 4D low_spec（配套传 high_mag 与 high_ref_phase）。"""
    _reject_bn_padding(inputs, lengths)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction, _ = model(
        inputs,
        high_mag=high_mag,
        high_ref_phase=high_ref_phase,
        mag_mode=mag_mode,
    )
    loss, parts = criterion(prediction, target, lengths, normalization_scale)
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
    high_mag=None,
    high_ref_phase=None,
    mag_mode="exact",
):
    """阶段 2 微调单步：重建损失 + 静音门控 MPD/MRD 对抗与特征匹配损失。"""
    _reject_bn_padding(inputs, lengths)
    model.train()
    gan_loss.train()

    prediction, _ = model(
        inputs,
        high_mag=high_mag,
        high_ref_phase=high_ref_phase,
        mag_mode=mag_mode,
    )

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
        rec_loss, rec_parts = criterion_rec(prediction, target, lengths, normalization_scale)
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
