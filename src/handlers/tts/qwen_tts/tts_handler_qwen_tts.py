import io
import os
import re
import time
import base64
from typing import Dict, Optional, cast
import librosa
import numpy as np
import dashscope
from loguru import logger
from pydantic import BaseModel, Field
from abc import ABC
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.contexts.session_context import SessionContext
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from engine_utils.directory_info import DirectoryInfo

class TTSConfig(HandlerBaseConfigModel, BaseModel):
    ref_audio_path: str = Field(default=None)
    ref_audio_text: str = Field(default=None)
    voice: str = Field(default=None)
    sample_rate: int = Field(default=24000)


class TTSContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config = None
        self.local_session_id = 0
        self.input_text = ''
        self.dump_audio = False
        self.audio_dump_file = None


class HandlerTTS(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

        self.ref_audio_path = None
        self.ref_audio_text = None
        self.voice = None
        self.ref_audio_buffer = None
        self.sample_rate = None
      

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            config_model=TTSConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, self.sample_rate))
        inputs = {
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT,
            )
        }
        outputs = {
            ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                type=ChatDataType.AVATAR_AUDIO,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs, outputs=outputs,
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
       config = cast(TTSConfig, handler_config)
       self.voice = config.voice
       self.sample_rate = config.sample_rate
       self.ref_audio_path = config.ref_audio_path
       self.ref_audio_text = config.ref_audio_text


    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, TTSConfig):
            handler_config = TTSConfig()
        context = TTSContext(session_context.session_info.session_id)
        context.input_text = ''
        if context.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(), 'temp',
                                            f"dump_avatar_audio_{context.session_id}_{time.localtime().tm_hour}_{time.localtime().tm_min}.pcm")
            context.audio_dump_file = open(dump_file_path, "wb")
        return context
    
    def start_context(self, session_context, context: HandlerContext):
        context = cast(TTSContext, context)
        # 初始化测试 - 使用QwenTTS进行测试
        try:
            dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                model="qwen-tts",
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                text="测试音频启动",
                voice="Ethan",
                stream=False
            )
        except Exception as e:
            logger.warning(f"QwenTTS初始化测试失败: {e}")

    def filter_text(self, text):
        pattern = r"[^a-zA-Z0-9\u4e00-\u9fff,.\~!?，。！？ ]"  # 匹配不在范围内的字符
        filtered_text = re.sub(pattern, "", text)
        return filtered_text

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        output_definition = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
        context = cast(TTSContext, context)
        if inputs.type == ChatDataType.AVATAR_TEXT:
            text = inputs.data.get_main_data()
        else:
            return
        speech_id = inputs.data.get_meta("speech_id")
        if (speech_id is None):
            speech_id = context.session_id

        if text is not None:
            text = re.sub(r"<\|.*?\|>", "", text)
            context.input_text += self.filter_text(text)

        text_end = inputs.data.get_meta("avatar_text_end", False)
        if not text_end:
            sentences = re.split(r'(?<=[,.~!?，。！？])', context.input_text)
            if len(sentences) > 2:  # 至少有一个完整句子
                # 处理短句子合并逻辑
                processed_sentences = []
                i = 0
                while i < len(sentences) - 1:  # 不处理最后一个句子（未完成部分）
                    current_sentence = sentences[i]
                    # 如果当前句子少于5个字符，尝试与下一个句子合并
                    if len(current_sentence.strip()) < 5 and i + 1 < len(sentences) - 1:
                        # 合并当前句子和下一个句子
                        merged_sentence = current_sentence + sentences[i + 1]
                        processed_sentences.append(merged_sentence)
                        i += 2  # 跳过下一个句子，因为已经合并了
                    else:
                        processed_sentences.append(current_sentence)
                        i += 1
                
                complete_sentences = processed_sentences
                context.input_text = sentences[-1]  # 剩余的未完成部分

                # 将所有完整句子拼接在一起处理
                combined_text = ''.join([sentence for sentence in complete_sentences if len(sentence.strip()) > 0])
                
                if len(combined_text.strip()) > 0:
                    logger.info('combined sentences: ' + combined_text)
                    
                    responses = dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                            model="qwen-tts",
                            api_key=os.getenv("DASHSCOPE_API_KEY"),
                            text=combined_text,
                            voice="Ethan",
                            stream=True
                        )
                    audio_chunks = []

                    for chunk in responses:
                        audio_string = chunk["output"]["audio"]["data"]
                        if audio_string:
                            wav_bytes = base64.b64decode(audio_string)
                            audio_np = np.frombuffer(wav_bytes, dtype=np.int16)
                            # 转换为float32格式并归一化
                            audio_float = audio_np.astype(np.float32) / 32767.0
                            audio_chunks.append(audio_float)
                    
                    # 拼接所有音频块
                    if audio_chunks:
                        output_audio = np.concatenate(audio_chunks)
                    else:
                        output_audio = np.array([], dtype=np.float32)
                    output_audio = output_audio[np.newaxis, ...]
                    output = DataBundle(output_definition)
                    output.set_main_data(output_audio)
                    output.add_meta("avatar_speech_end", False)
                    output.add_meta("speech_id", speech_id)
                    context.submit_data(output)
        else:
            logger.info('last sentence' + context.input_text)
            if context.input_text is not None and len(context.input_text.strip()) > 0:
                    responses = dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                            model="qwen-tts",
                            api_key=os.getenv("DASHSCOPE_API_KEY"),
                            text=context.input_text,
                            voice="Ethan",
                            stream=True
                        )
                    audio_chunks = []

                    for chunk in responses:
                        audio_string = chunk["output"]["audio"]["data"]
                        if audio_string:
                            wav_bytes = base64.b64decode(audio_string)
                            audio_np = np.frombuffer(wav_bytes, dtype=np.int16)
                            # 转换为float32格式并归一化
                            audio_float = audio_np.astype(np.float32) / 32767.0
                            audio_chunks.append(audio_float)
                    
                    # 拼接所有音频块
                    if audio_chunks:
                        output_audio = np.concatenate(audio_chunks)
                    else:
                        output_audio = np.array([], dtype=np.float32)
                    output_audio = output_audio[np.newaxis, ...]
                    output = DataBundle(output_definition)
                    output.set_main_data(output_audio)
                    output.add_meta("avatar_speech_end", False)
                    output.add_meta("speech_id", speech_id)
                    context.submit_data(output)
            context.input_text = ''
            output = DataBundle(output_definition)
            output.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
            output.add_meta("avatar_speech_end", True)
            output.add_meta("speech_id", speech_id)
            context.submit_data(output)
            logger.info(f"speech end")

    def destroy_context(self, context: HandlerContext):
        context = cast(TTSContext, context)
        logger.info('destroy context')

