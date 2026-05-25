import streamlit as st
import requests
import json
import re
from io import BytesIO
from docx import Document
from moviepy import VideoFileClip
import tempfile
import os
import base64
from PIL import Image

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def create_docx(text):
    doc = Document()
    doc.add_heading('视频分析结果', 0)
    doc.add_paragraph(text)
    bio = BytesIO()
    doc.save(bio)
    return bio.getvalue()


def process_video_resource(video_file):
    tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tmp_video.write(video_file.read())
    tmp_video_path = tmp_video.name
    tmp_video.close()

    try:
        video = VideoFileClip(tmp_video_path)
        tmp_audio_path = tmp_video_path.replace('.mp4', '.mp3')
        video.audio.write_audiofile(tmp_audio_path, logger=None)

        with open(tmp_audio_path, 'rb') as f:
            audio_bytes = f.read()

        os.remove(tmp_audio_path)
        return audio_bytes, tmp_video_path
    except Exception as e:
        st.error(f"视频解析失败: {e}")
        return None, None


def analyze_video_vision(api_key, video_path, transcript):
    try:
        video = VideoFileClip(video_path)
        times = [1.0, video.duration / 2, video.duration - 1.0]
        frames_b64 = []

        for t in times:
            frame = video.get_frame(max(0, t))
            img = Image.fromarray(frame).convert("RGB")
            img.thumbnail((512, 512))
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            frames_b64.append(base64.b64encode(buffered.getvalue()).decode())
        video.close()

        url = "https://api.siliconflow.cn/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json"
        }

        content = [{"type": "text", "text": f"这是视频语音转文字的内容: {transcript}\n请结合图片总结视频发生了什么。"}]
        for b64 in frames_b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })

        payload = {
            "model": "Qwen/Qwen3-VL-8B-Instruct",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1024,
            "temperature": 0.7
        }

        response = requests.post(url, json=payload, headers=headers)

        if response.status_code != 200:
            return f"API 报错 (状态码 {response.status_code}): {response.text}"

        return response.json()['choices'][0]['message']['content']

    except Exception as e:
        return f"视觉分析过程发生异常: {str(e)}"


# ---------------------------------------------------------------------------
# 新增：通用 LLM 调用（DeepSeek 文本生成）
# ---------------------------------------------------------------------------

def call_deepseek(api_key, system_prompt, user_prompt, temperature=0.7, max_tokens=4096):
    """调用 SiliconFlow 的 DeepSeek-V3 模型进行文本推理"""
    url = "https://api.siliconflow.cn/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "deepseek-ai/DeepSeek-V3",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    resp = requests.post(url, json=payload, headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"DeepSeek API 报错 (状态码 {resp.status_code}): {resp.text}")
    return resp.json()['choices'][0]['message']['content']


def parse_script_json(raw_text):
    """从 LLM 返回的文本中提取 JSON 脚本列表，失败则返回 None"""
    # 尝试直接解析
    try:
        data = json.loads(raw_text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # 尝试提取 ```json ... ``` 代码块
    match = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw_text)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

    # 尝试提取 [...] 数组
    match = re.search(r'\[[\s\S]*?\]', raw_text)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# 页面配置 & 会话状态初始化
# ---------------------------------------------------------------------------

st.set_page_config(page_title="AI 视频深度理解", page_icon="🎬")

# 初始化跨页面共享的会话状态
defaults = {
    "transcript": "",
    "vision_summary": "",
    "script": None,          # list[dict] 或 None
    "refined_script": None,  # list[dict] 或 None
    "last_user_request": "", # 记录上一次修改需求
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ---------------------------------------------------------------------------
# 侧边栏：设置 + 导航
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ 设置")
    api_key = st.text_input("输入 SiliconFlow API Key", type="password")

    st.divider()
    st.header("📌 功能导航")
    page = st.selectbox(
        "选择页面",
        ["📤 媒体解析", "📋 脚本生成", "✏️ 创意修改"],
        label_visibility="collapsed"
    )

# ---------------------------------------------------------------------------
# 页面 1：媒体解析（原有功能 + 状态持久化）
# ---------------------------------------------------------------------------

if page == "📤 媒体解析":
    st.title("🎬 SenseVoice & Vision AI")
    st.caption("语音转文字 + 画面深度理解")

    st.subheader("上传媒体文件")
    uploaded_file = st.file_uploader(
        "支持 mp4, mov, mp3, wav 等格式",
        type=["mp3", "wav", "m4a", "mp4", "mov", "avi", "mkv"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        file_extension = uploaded_file.name.split('.')[-1].lower()
        VIDEO_EXTENSIONS = ["mp4", "mov", "avi", "mkv"]
        is_video = file_extension in VIDEO_EXTENSIONS

        if is_video:
            st.video(uploaded_file)
        else:
            st.audio(uploaded_file)

        if st.button("🚀 开始深度分析"):
            if not api_key:
                st.error("请先输入 API Key！")
            else:
                with st.spinner("AI 正在解析..."):
                    video_path = None
                    try:
                        if is_video:
                            final_audio_bytes, video_path = process_video_resource(uploaded_file)
                        else:
                            final_audio_bytes = uploaded_file.getvalue()

                        if not final_audio_bytes:
                            st.error("无法提取音频内容。")
                            st.stop()

                        # 语音转文字
                        url = "https://api.siliconflow.cn/v1/audio/transcriptions"
                        headers = {"Authorization": f"Bearer {api_key.strip()}"}
                        payload = {"model": "FunAudioLLM/SenseVoiceSmall"}
                        files = {"file": ("input.mp3", final_audio_bytes, "audio/mpeg")}

                        resp = requests.post(url, data=payload, files=files, headers=headers)

                        if resp.status_code != 200:
                            st.error(f"语音识别 API 报错: {resp.text}")
                            st.stop()

                        result_text = resp.json().get("text", "")

                        # 视觉理解
                        vision_summary = ""
                        if is_video and video_path and os.path.exists(video_path):
                            with st.status("正在进行视觉抽帧分析...", expanded=False):
                                vision_summary = analyze_video_vision(api_key, video_path, result_text)
                        else:
                            vision_summary = "（音频文件，跳过视觉分析）"

                        # ---- 持久化到 session_state ----
                        st.session_state.transcript = result_text
                        st.session_state.vision_summary = vision_summary
                        st.session_state.script = None
                        st.session_state.refined_script = None

                        # 展示结果
                        st.success("分析完成！")

                        st.markdown("### 📝 语音转文字")
                        st.write(result_text if result_text else "未识别到文字内容")

                        if is_video:
                            st.markdown("### 🧠 视觉画面理解")
                            st.info(vision_summary)

                        full_content = f"【语音内容】\n{result_text}\n\n【视觉分析】\n{vision_summary}"
                        docx_data = create_docx(full_content)
                        st.download_button("📄 下载完整分析报告 (Word)", data=docx_data, file_name="分析报告.docx")

                    except Exception as e:
                        st.error(f"分析过程中发生异常: {str(e)}")
                    finally:
                        if video_path and os.path.exists(video_path):
                            os.remove(video_path)

# ---------------------------------------------------------------------------
# 页面 2：视频拍摄脚本生成
# ---------------------------------------------------------------------------

elif page == "📋 脚本生成":
    st.title("📋 视频拍摄脚本生成")
    st.caption("基于解析内容，AI 导演还原专业拍摄脚本")

    # 检查是否有上游数据
    if not st.session_state.transcript:
        st.warning("⚠️ 请先在「媒体解析」页面上传文件并完成分析。")
        st.stop()

    # 展示原始解析数据（可折叠）
    with st.expander("📄 查看原始解析数据", expanded=False):
        st.markdown("**语音转文字内容：**")
        st.text(st.session_state.transcript)
        if st.session_state.vision_summary:
            st.markdown("**视觉画面理解：**")
            st.info(st.session_state.vision_summary)

    st.divider()

    # 生成脚本按钮
    if st.button("🎬 生成拍摄脚本", type="primary"):
        if not api_key:
            st.error("请先在侧边栏输入 API Key！")
        else:
            with st.spinner("AI 导演正在编写脚本..."):
                try:
                    system_prompt = (
                        "你是一个专业的影视导演，擅长将视频素材解析成标准的分镜头拍摄脚本。"
                        "请严格按照 JSON 数组格式输出，每个元素包含四个字段："
                        "镜号（整数）、画面内容（字符串）、拍摄手法（字符串，包含景别与运镜描述）、音频/台词（字符串）。"
                        "不要输出任何 JSON 之外的解释文字。"
                    )
                    user_prompt = (
                        "请根据以下视频解析内容，还原其拍摄脚本，要求包含镜号、画面、运镜、音频四个维度。\n\n"
                        f"【语音转文字内容】\n{st.session_state.transcript}\n\n"
                        f"【视觉画面理解】\n{st.session_state.vision_summary}\n\n"
                        "请输出 JSON 数组，格式示例：\n"
                        '[{"镜号": 1, "画面内容": "...", "拍摄手法": "...", "音频/台词": "..."}]'
                    )

                    raw = call_deepseek(api_key, system_prompt, user_prompt)
                    script = parse_script_json(raw)

                    if script is None:
                        st.error("AI 返回格式解析失败，请重试。原始返回内容：")
                        st.text(raw)
                    else:
                        st.session_state.script = script
                        st.session_state.refined_script = None
                        st.success(f"脚本生成完成！共 {len(script)} 个镜头。")

                except Exception as e:
                    st.error(f"脚本生成失败: {str(e)}")

    # 展示已生成的脚本
    if st.session_state.script:
        st.divider()
        st.markdown("### 🎥 分镜头拍摄脚本")

        # 构建表格数据
        rows = []
        for shot in st.session_state.script:
            rows.append({
                "镜号": shot.get("镜号", ""),
                "画面内容": shot.get("画面内容", ""),
                "拍摄手法": shot.get("拍摄手法", ""),
                "音频/台词": shot.get("音频/台词", "")
            })

        st.dataframe(
            rows,
            use_container_width=True,
            column_config={
                "镜号": st.column_config.NumberColumn(width="small"),
                "画面内容": st.column_config.TextColumn(width="medium"),
                "拍摄手法": st.column_config.TextColumn(width="medium"),
                "音频/台词": st.column_config.TextColumn(width="medium"),
            }
        )

        # 下载脚本为 Word
        doc_lines = ["视频拍摄脚本\n"]
        for shot in st.session_state.script:
            doc_lines.append(
                f"镜号 {shot.get('镜号', '')}\n"
                f"画面内容: {shot.get('画面内容', '')}\n"
                f"拍摄手法: {shot.get('拍摄手法', '')}\n"
                f"音频/台词: {shot.get('音频/台词', '')}\n"
                f"{'─' * 40}\n"
            )
        docx_data = create_docx("\n".join(doc_lines))
        st.download_button("📄 下载拍摄脚本 (Word)", data=docx_data, file_name="拍摄脚本.docx")

# ---------------------------------------------------------------------------
# 页面 3：脚本创意修改
# ---------------------------------------------------------------------------

elif page == "✏️ 创意修改":
    st.title("✏️ 脚本创意修改")
    st.caption("在保留拍摄手法与运镜逻辑的前提下，修改画面主体与台词")

    if not st.session_state.script:
        st.warning("⚠️ 请先在「脚本生成」页面生成拍摄脚本。")
        st.stop()

    # 当前生效的脚本：优先使用 refined_script
    current_script = st.session_state.refined_script or st.session_state.script

    st.markdown("### 📋 当前脚本")
    rows = []
    for shot in current_script:
        rows.append({
            "镜号": shot.get("镜号", ""),
            "画面内容": shot.get("画面内容", ""),
            "拍摄手法": shot.get("拍摄手法", ""),
            "音频/台词": shot.get("音频/台词", "")
        })
    st.dataframe(rows, use_container_width=True)

    st.divider()

    # 用户修改需求
    st.markdown("### 🎨 输入修改需求")
    user_request = st.text_area(
        "描述你想要的修改",
        placeholder="例如：把这个科技风的视频改成田园风；把主角从男生换成猫；将场景从办公室移到海边...",
        value=st.session_state.last_user_request,
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        regenerate = st.button("🔄 重新生成", type="primary")
    with col2:
        if st.button("🔄 重置为原始脚本"):
            st.session_state.refined_script = None
            st.session_state.last_user_request = ""
            st.rerun()

    if regenerate:
        if not user_request.strip():
            st.error("请输入修改需求。")
        elif not api_key:
            st.error("请先在侧边栏输入 API Key！")
        else:
            with st.spinner("AI 正在按需求修改脚本..."):
                try:
                    original_json = json.dumps(current_script, ensure_ascii=False, indent=2)

                    system_prompt = (
                        "你是一个严谨的脚本编辑。你的任务是修改分镜头脚本。"
                        "核心规则：\n"
                        "1. 严格保留每一个镜头的「拍摄手法」字段，一个字都不能改。\n"
                        "2. 严格保留「镜号」及其顺序。\n"
                        "3. 仅根据用户需求修改「画面内容」和「音频/台词」两个字段。\n"
                        "4. 保持修改后内容的逻辑连贯性和节奏感。\n"
                        "5. 以 JSON 数组格式输出完整脚本，不要输出任何解释文字。"
                    )
                    user_prompt = (
                        f"【用户修改需求】\n{user_request.strip()}\n\n"
                        f"【原始脚本 JSON】\n{original_json}\n\n"
                        "请输出修改后的完整脚本 JSON 数组。"
                    )

                    raw = call_deepseek(api_key, system_prompt, user_prompt, temperature=0.8)
                    refined = parse_script_json(raw)

                    if refined is None:
                        st.error("AI 返回格式解析失败，请重试。原始返回内容：")
                        st.text(raw)
                    else:
                        st.session_state.refined_script = refined
                        st.session_state.last_user_request = user_request
                        st.success("脚本修改完成！")
                        st.rerun()

                except Exception as e:
                    st.error(f"脚本修改失败: {str(e)}")

    # 如果有修改后的脚本，展示对比
    if st.session_state.refined_script:
        st.divider()
        st.markdown("### 🔍 修改前后对比")

        original = st.session_state.script
        refined = st.session_state.refined_script

        max_len = max(len(original), len(refined))

        for i in range(max_len):
            orig_shot = original[i] if i < len(original) else None
            refd_shot = refined[i] if i < len(refined) else None

            shot_num = refd_shot.get("镜号", i + 1) if refd_shot else orig_shot.get("镜号", i + 1)

            with st.container():
                st.markdown(f"**镜号 {shot_num}**")

                c1, c2 = st.columns(2)

                with c1:
                    st.markdown("##### 修改前")
                    if orig_shot:
                        st.caption(f"画面: {orig_shot.get('画面内容', '')}")
                        st.caption(f"手法: {orig_shot.get('拍摄手法', '')}")
                        st.caption(f"台词: {orig_shot.get('音频/台词', '')}")
                    else:
                        st.caption("（无）")

                with c2:
                    st.markdown("##### 修改后")
                    if refd_shot:
                        st.caption(f"画面: {refd_shot.get('画面内容', '')}")
                        st.caption(f"手法: {refd_shot.get('拍摄手法', '')}")
                        st.caption(f"台词: {refd_shot.get('音频/台词', '')}")
                    else:
                        st.caption("（无）")

                st.divider()

        # 下载修改后的脚本
        doc_lines = ["脚本创意修改结果\n\n"]
        for shot in refined:
            doc_lines.append(
                f"镜号 {shot.get('镜号', '')}\n"
                f"画面内容: {shot.get('画面内容', '')}\n"
                f"拍摄手法: {shot.get('拍摄手法', '')}\n"
                f"音频/台词: {shot.get('音频/台词', '')}\n"
                f"{'─' * 40}\n"
            )
        docx_data = create_docx("\n".join(doc_lines))
        st.download_button("📄 下载修改后脚本 (Word)", data=docx_data, file_name="修改后脚本.docx")
