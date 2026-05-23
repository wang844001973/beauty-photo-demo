"""
照片人物美颜 Demo - Gradio Web UI

Usage:
    python app.py
"""

import numpy as np
import gradio as gr
from pipeline import BeautyPipeline

pipeline = BeautyPipeline()


def process_image(
    image,
    # 祛痘祛斑
    acne_remove, spot_remove,
    # 磨皮
    smooth_strength, detail_preserve,
    # 美肤
    skin_evenness, brightness_boost, glow_intensity, tone_warm,
    # 美白
    whiteness, tone_style, transparency, shadow_lift,
    # 美牙
    teeth_whiten_strength, teeth_brightness, yellow_remove,
    # 大眼
    eye_enlarge_strength, outer_corner_lift, pupil_brighten,
    # 瘦鼻
    nose_slim_strength, nose_wing_narrow, bridge_highlight,
    # 丰唇
    lip_size, lip_fullness, lip_color, lip_smooth,
    # 瘦脸
    face_slim_strength, jaw_narrow, chin_shape,
    # 瘦身
    waist_slim, shoulder_slim,
):
    """Process image through beauty pipeline."""

    if image is None:
        return None, "请上传一张包含人脸的照片"

    # Convert RGB to BGR for OpenCV processing
    img_bgr = image[:, :, ::-1].copy()

    # Build params dict - only include modules with non-zero params
    params = {}

    # 祛痘祛斑
    if acne_remove > 0 or spot_remove > 0:
        params["blemish_remove"] = {
            "acne_remove": acne_remove,
            "spot_remove": spot_remove,
        }

    # 磨皮
    if smooth_strength > 0:
        params["skin_smooth"] = {
            "smooth_strength": smooth_strength,
            "detail_preserve": detail_preserve,
        }

    # 美肤
    if skin_evenness > 0 or brightness_boost > 0 or glow_intensity > 0 or tone_warm != 0:
        params["skin_beautify"] = {
            "evenness": skin_evenness,
            "brightness_boost": brightness_boost,
            "glow_intensity": glow_intensity,
            "tone_warm": tone_warm,
        }

    # 美白
    if whiteness > 0 or transparency > 0 or shadow_lift > 0:
        params["skin_whiten"] = {
            "whiteness": whiteness,
            "tone_style": tone_style,
            "transparency": transparency,
            "shadow_lift": shadow_lift,
        }

    # 美牙
    if teeth_whiten_strength > 0 or teeth_brightness > 0 or yellow_remove > 0:
        params["teeth_whiten"] = {
            "whiten_strength": teeth_whiten_strength,
            "brightness": teeth_brightness,
            "yellow_remove": yellow_remove,
        }

    # 大眼
    if eye_enlarge_strength > 0 or outer_corner_lift != 0 or pupil_brighten > 0:
        params["eye_enlarge"] = {
            "enlarge_strength": eye_enlarge_strength,
            "outer_corner_lift": outer_corner_lift,
            "pupil_brighten": pupil_brighten,
        }

    # 瘦鼻
    if nose_slim_strength > 0 or nose_wing_narrow > 0 or bridge_highlight > 0:
        params["nose_slim"] = {
            "slim_strength": nose_slim_strength,
            "wing_narrow": nose_wing_narrow,
            "bridge_highlight": bridge_highlight,
        }

    # 丰唇
    if lip_size != 0 or lip_fullness > 0 or lip_color or lip_smooth > 0:
        params["lip_enhance"] = {
            "lip_size": lip_size,
            "lip_fullness": lip_fullness,
            "lip_color": lip_color if lip_color else None,
            "lip_smooth": lip_smooth,
        }

    # 瘦脸
    if face_slim_strength > 0 or jaw_narrow > 0 or chin_shape != 0:
        params["face_slim"] = {
            "slim_strength": face_slim_strength,
            "jaw_narrow": jaw_narrow,
            "chin_shape": chin_shape,
        }

    # 瘦身
    if waist_slim > 0 or shoulder_slim > 0:
        params["body_slim"] = {
            "waist_slim": waist_slim,
            "shoulder_slim": shoulder_slim,
        }

    if not params:
        return image, "所有参数均为 0，请调整参数后重试"

    # Process
    result = pipeline.process(img_bgr, params)

    if "error" in result and result.get("faces_detected", 0) == 0:
        return image, f"⚠️ {result['error']}"

    # Convert BGR back to RGB
    output = result["image"][:, :, ::-1]

    info = f"✅ 处理完成！检测到 {result['faces_detected']} 张人脸"
    if result.get("face_regions"):
        info += "，已应用以下模块：" + "、".join(params.keys())

    return output, info


def reset_all():
    """Reset all parameters to default."""
    return (
        0, 0,       # blemish
        0, 70,      # smooth
        0, 0, 0, 0, # beautify
        0, "neutral", 0, 0,  # whiten
        0, 0, 0,    # teeth
        0, 0, 0,    # eye
        0, 0, 0,    # nose
        0, 0, None, 0,  # lip
        0, 0, 0,    # face slim
        0, 0,       # body slim
    )


def apply_preset(preset_name):
    """Apply preset parameter combinations."""
    presets = {
        "自然清新": {
            "smooth_strength": 25, "detail_preserve": 80,
            "skin_evenness": 30, "brightness_boost": 15, "glow_intensity": 10,
            "whiteness": 15, "tone_style": "neutral",
            "eye_enlarge_strength": 10,
        },
        "精致美颜": {
            "acne_remove": 50, "spot_remove": 40,
            "smooth_strength": 45, "detail_preserve": 60,
            "skin_evenness": 50, "brightness_boost": 25, "glow_intensity": 20,
            "whiteness": 30, "tone_style": "neutral", "transparency": 20, "shadow_lift": 15,
            "eye_enlarge_strength": 25,
            "nose_slim_strength": 15, "bridge_highlight": 20,
            "face_slim_strength": 20, "jaw_narrow": 15,
        },
        "冷白皮": {
            "smooth_strength": 35, "detail_preserve": 70,
            "skin_evenness": 40, "brightness_boost": 20,
            "whiteness": 50, "tone_style": "cool", "transparency": 25, "shadow_lift": 20,
            "glow_intensity": 15,
            "eye_enlarge_strength": 20, "pupil_brighten": 15,
        },
        "暖白皮": {
            "smooth_strength": 30, "detail_preserve": 75,
            "skin_evenness": 35, "brightness_boost": 20,
            "whiteness": 40, "tone_style": "warm", "transparency": 20, "shadow_lift": 15,
            "glow_intensity": 20,
            "lip_size": 5, "lip_fullness": 10,
        },
    }

    p = presets.get(preset_name, {})
    return (
        p.get("acne_remove", 0), p.get("spot_remove", 0),
        p.get("smooth_strength", 0), p.get("detail_preserve", 70),
        p.get("skin_evenness", 0), p.get("brightness_boost", 0),
        p.get("glow_intensity", 0), p.get("tone_warm", 0),
        p.get("whiteness", 0), p.get("tone_style", "neutral"),
        p.get("transparency", 0), p.get("shadow_lift", 0),
        p.get("teeth_whiten_strength", 0), p.get("teeth_brightness", 0), p.get("yellow_remove", 0),
        p.get("eye_enlarge_strength", 0), p.get("outer_corner_lift", 0), p.get("pupil_brighten", 0),
        p.get("nose_slim_strength", 0), p.get("nose_wing_narrow", 0), p.get("bridge_highlight", 0),
        p.get("lip_size", 0), p.get("lip_fullness", 0), p.get("lip_color", None), p.get("lip_smooth", 0),
        p.get("face_slim_strength", 0), p.get("jaw_narrow", 0), p.get("chin_shape", 0),
        p.get("waist_slim", 0), p.get("shoulder_slim", 0),
    )


# Build Gradio UI
with gr.Blocks(
    title="照片人物美颜 Demo",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown("""
    # 📸 照片人物美颜 Demo
    上传一张包含人脸的照片，调整参数实时预览美颜效果。基于 **InsightFace + OpenCV** 实现。
    """)

    with gr.Row():
        # Left: Image input/output
        with gr.Column(scale=1):
            input_image = gr.Image(label="📷 上传照片", type="numpy")
            output_image = gr.Image(label="✨ 处理结果", type="numpy")
            info_text = gr.Textbox(label="状态", interactive=False)

            with gr.Row():
                process_btn = gr.Button("🎨 开始美颜", variant="primary", size="lg")
                reset_btn = gr.Button("🔄 重置参数", size="lg")

        # Right: Parameters
        with gr.Column(scale=1):
            # Presets
            gr.Markdown("### 🎯 一键预设")
            with gr.Row():
                preset_btn1 = gr.Button("🌿 自然清新")
                preset_btn2 = gr.Button("💎 精致美颜")
                preset_btn3 = gr.Button("❄️ 冷白皮")
                preset_btn4 = gr.Button("🌅 暖白皮")

            # Parameters by module
            gr.Markdown("### 🎛️ 参数调整")

            # 祛痘祛斑
            with gr.Accordion("🩹 祛痘祛斑", open=False):
                acne_remove = gr.Slider(0, 100, value=0, step=5, label="痘痘修复")
                spot_remove = gr.Slider(0, 100, value=0, step=5, label="色斑修复")

            # 磨皮
            with gr.Accordion("✨ 磨皮", open=False):
                smooth_strength = gr.Slider(0, 100, value=0, step=5, label="磨皮强度")
                detail_preserve = gr.Slider(0, 100, value=70, step=5, label="纹理保留度")

            # 美肤
            with gr.Accordion("🌹 美肤", open=False):
                skin_evenness = gr.Slider(0, 100, value=0, step=5, label="肤色均匀度")
                brightness_boost = gr.Slider(0, 100, value=0, step=5, label="去暗沉")
                glow_intensity = gr.Slider(0, 100, value=0, step=5, label="光泽感")
                tone_warm = gr.Slider(-50, 50, value=0, step=5, label="色调偏移 (←冷 暖→)")

            # 美白
            with gr.Accordion("🤍 美白", open=False):
                whiteness = gr.Slider(0, 100, value=0, step=5, label="美白强度")
                tone_style = gr.Radio(["cool", "neutral", "warm"], value="neutral", label="白皮风格")
                transparency = gr.Slider(0, 100, value=0, step=5, label="通透感")
                shadow_lift = gr.Slider(0, 100, value=0, step=5, label="阴影提亮")

            # 美牙
            with gr.Accordion("🦷 美牙", open=False):
                teeth_whiten_strength = gr.Slider(0, 100, value=0, step=5, label="美白强度")
                teeth_brightness = gr.Slider(0, 100, value=0, step=5, label="亮度提升")
                yellow_remove = gr.Slider(0, 100, value=0, step=5, label="去黄强度")

            # 大眼
            with gr.Accordion("👁️ 大眼", open=False):
                eye_enlarge_strength = gr.Slider(0, 100, value=0, step=5, label="眼睛放大")
                outer_corner_lift = gr.Slider(-50, 50, value=0, step=5, label="外眼角上提")
                pupil_brighten = gr.Slider(0, 100, value=0, step=5, label="瞳孔增亮")

            # 瘦鼻
            with gr.Accordion("👃 瘦鼻", open=False):
                nose_slim_strength = gr.Slider(0, 100, value=0, step=5, label="整体瘦鼻")
                nose_wing_narrow = gr.Slider(0, 100, value=0, step=5, label="鼻翼缩窄")
                bridge_highlight = gr.Slider(0, 100, value=0, step=5, label="鼻梁高光")

            # 丰唇
            with gr.Accordion("💋 丰唇", open=False):
                lip_size = gr.Slider(-50, 50, value=0, step=5, label="唇部大小")
                lip_fullness = gr.Slider(0, 100, value=0, step=5, label="饱满度")
                lip_color = gr.ColorPicker(label="唇色 (可选)", value=None)
                lip_smooth = gr.Slider(0, 100, value=0, step=5, label="唇纹平滑")

            # 瘦脸
            with gr.Accordion("🪞 瘦脸", open=False):
                face_slim_strength = gr.Slider(0, 100, value=0, step=5, label="整体瘦脸")
                jaw_narrow = gr.Slider(0, 100, value=0, step=5, label="下颌线内收")
                chin_shape = gr.Slider(-50, 50, value=0, step=5, label="下巴形状 (←圆润 尖削→)")

            # 瘦身
            with gr.Accordion("💃 瘦身", open=False):
                waist_slim = gr.Slider(0, 100, value=0, step=5, label="腰部瘦身")
                shoulder_slim = gr.Slider(0, 100, value=0, step=5, label="肩部瘦身")

    # Collect all parameter components
    all_params = [
        acne_remove, spot_remove,
        smooth_strength, detail_preserve,
        skin_evenness, brightness_boost, glow_intensity, tone_warm,
        whiteness, tone_style, transparency, shadow_lift,
        teeth_whiten_strength, teeth_brightness, yellow_remove,
        eye_enlarge_strength, outer_corner_lift, pupil_brighten,
        nose_slim_strength, nose_wing_narrow, bridge_highlight,
        lip_size, lip_fullness, lip_color, lip_smooth,
        face_slim_strength, jaw_narrow, chin_shape,
        waist_slim, shoulder_slim,
    ]

    # Wire up process button
    process_btn.click(
        fn=process_image,
        inputs=[input_image] + all_params,
        outputs=[output_image, info_text],
    )

    # Wire up reset button
    reset_btn.click(
        fn=reset_all,
        outputs=all_params,
    )

    # Wire up preset buttons
    all_param_outputs = all_params  # same components for output
    preset_btn1.click(fn=lambda: apply_preset("自然清新"), outputs=all_param_outputs)
    preset_btn2.click(fn=lambda: apply_preset("精致美颜"), outputs=all_param_outputs)
    preset_btn3.click(fn=lambda: apply_preset("冷白皮"), outputs=all_param_outputs)
    preset_btn4.click(fn=lambda: apply_preset("暖白皮"), outputs=all_param_outputs)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
