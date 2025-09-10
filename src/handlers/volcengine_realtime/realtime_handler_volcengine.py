

import re
import json
import asyncio
import websockets
import uuid
import gzip
from typing import Dict, Optional, cast
from loguru import logger
import numpy as np
from pydantic import BaseModel, Field
from abc import ABC
import os

# 导入火山引擎协议模块
try:
    from . import protocol
except ImportError:
    import protocol
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.contexts.session_context import SessionContext

from engine_utils.directory_info import DirectoryInfo
from engine_utils.general_slicer import SliceContext, slice_data


class VolcengineRealtimeConfig(HandlerBaseConfigModel, BaseModel):
    """火山引擎实时对话配置"""
    app_id: str = Field(default="")
    access_token: str = Field(default="")
    cluster: str = Field(default="volcengine_streaming_common")
    api_url: str = Field(default="wss://openspeech.bytedance.com/api/v3/realtime/dialogue")
    uid: str = Field(default="streaming_asr_demo")
    workflow: str = Field(default="audio_in,resample,partition,vad,fe,decode,itn,nlu_punctuate")
    show_utterances: bool = Field(default=True)
    result_type: str = Field(default="full")
    
    # ASR配置
    format: str = Field(default="pcm")
    rate: int = Field(default=16000)
    language: str = Field(default="zh-CN")
    bits: int = Field(default=16)
    end_smooth_window_ms: int = Field(default=1500, description="用户停止说话判断时间，范围[500ms, 1500ms]")
    
    # TTS配置
    tts_enabled: bool = Field(default=True, description="是否启用TTS功能")
    tts_audio_format: str = Field(default="pcm_s16le", description="TTS音频格式: pcm, pcm_s16le")
    tts_sample_rate: int = Field(default=24000, description="TTS采样率: 24000Hz")
    tts_channel: int = Field(default=1, description="TTS声道数: 1(单声道)")
    tts_speaker: str = Field(default="zh_female_vv_jupiter_bigtts", description="TTS发音人")
    
    # Dialog配置
    bot_name: str = Field(default="豆包", description="基础人设信息，最长20个字符")
    system_role: str = Field(default="你使用活泼灵动的女声，性格开朗，热爱生活。", description="背景人设信息")
    speaking_style: str = Field(default="你的说话风格简洁明了，语速适中，语调自然。", description="对话风格配置")
    dialog_id: str = Field(default="", description="用于加载相同dialog id的session对话记录，提升上下文记忆")
    
    # Location配置
    location_longitude: Optional[float] = Field(default=None, description="经度")
    location_latitude: Optional[float] = Field(default=None, description="纬度")
    location_city: str = Field(default="北京", description="城市")
    location_country: str = Field(default="中国", description="国家")
    location_country_code: str = Field(default="CN", description="国家代码")
    location_province: str = Field(default="", description="省份")
    location_district: str = Field(default="", description="区县")
    location_town: str = Field(default="", description="乡镇")
    location_address: str = Field(default="", description="详细地址")
    
    # 安全审核配置
    strict_audit: bool = Field(default=False, description="安全审核等级：true严格审核，false普通审核")
    audit_response: str = Field(default="抱歉，您的请求包含敏感内容，请重新输入。", description="命中安全审核后的自定义回复")
    
    # 联网搜索配置
    enable_volc_websearch: bool = Field(default=False, description="开关内置联网功能")
    volc_websearch_type: str = Field(default="web_summary", description="搜索服务类型，web_summary总结版(默认)，web普通版")
    volc_websearch_api_key: str = Field(default="", description="融合信息搜索API服务访问密钥")
    volc_websearch_result_count: int = Field(default=10, description="搜索结果条数，最多50条，默认10条")
    volc_websearch_no_result_message: str = Field(default="抱歉，没有找到相关信息。", description="无搜索结果时的回复话术")
    
    # 限流配置
    qpm_limit: int = Field(default=60, description="每分钟查询限制(Query Per Minute)")
    tpm_limit: int = Field(default=100000, description="每分钟Token限制(Tokens Per Minute)")


class VolcengineRealtimeContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config = None
        self.local_session_id = 0
        self.output_audios = []
        self.audio_slice_context = SliceContext.create_numpy_slice_context(
            slice_size=16000,
            slice_axis=0,
        )
        self.cache = {}
        self.dialog_id = None  # 保存从火山引擎返回的dialog_id，用于上下文连续性
        self.session_active = False  # 标识当前session是否处于活跃状态

        self.dump_audio = True
        self.audio_dump_file = None
        if self.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(),
                                          "dump_talk_audio.pcm")
            self.audio_dump_file = open(dump_file_path, "wb")
        self.shared_states = None


class HandlerVolcengineRealtime(HandlerBase, ABC):
    def __init__(self):
        super().__init__()
        self.config = None
        self.websocket = None
        self.is_connected = False
        self.connect_id = None
        self.session_id = str(uuid.uuid4())
        self.logid = None

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="VolcengineRealtime",
            config_model=VolcengineRealtimeConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        # 定义输出数据格式
        text_definition = DataBundleDefinition()
        text_definition.add_entry(DataBundleEntry.create_text_entry("human_text"))
        
        audio_definition = DataBundleDefinition()
        audio_definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, 24000))
        
        inputs = {
            ChatDataType.HUMAN_AUDIO: HandlerDataInfo(
                type=ChatDataType.HUMAN_AUDIO,
            )
        }
        outputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
                definition=text_definition,
            ),
            ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                type=ChatDataType.AVATAR_TEXT,
                definition=text_definition,
            ),
            ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                type=ChatDataType.AVATAR_AUDIO,
                definition=audio_definition,
            )
        }
        return HandlerDetail(
            inputs=inputs, outputs=outputs,
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        if isinstance(handler_config, VolcengineRealtimeConfig):
            self.config = handler_config
        else:
            self.config = VolcengineRealtimeConfig()
        
        # 将配置参数作为handler属性
        self.app_id = self.config.app_id
        self.access_token = self.config.access_token
        self.cluster = self.config.cluster
        self.api_url = self.config.api_url
        self.uid = self.config.uid
        self.workflow = self.config.workflow
        
        # ASR配置
        self.asr_format = self.config.format
        self.asr_rate = self.config.rate
        self.asr_language = self.config.language
        self.asr_bits = self.config.bits
        
        # TTS配置
        self.tts_enabled = self.config.tts_enabled
        self.tts_audio_format = self.config.tts_audio_format
        self.tts_sample_rate = self.config.tts_sample_rate
        self.tts_channel = self.config.tts_channel
        self.tts_speaker = self.config.tts_speaker
        
        # 限流配置
        self.qpm_limit = self.config.qpm_limit
        self.tpm_limit = self.config.tpm_limit
        
        # 生成连接ID
        self.connect_id = str(uuid.uuid4())
        
        logger.info(f"Volcengine Realtime handler loaded with config:")
        logger.info(f"  App ID: {self.app_id}")
        logger.info(f"  API URL: {self.api_url}")
        logger.info(f"  Connect ID: {self.connect_id}")
        logger.info(f"  ASR: {self.asr_format}, {self.asr_rate}Hz, {self.asr_bits}bit, {self.asr_language}")
        logger.info(f"  TTS: {self.tts_audio_format}, {self.tts_sample_rate}Hz, {self.tts_channel}ch, speaker: {self.tts_speaker}")
        logger.info(f"  Limits: QPM={self.qpm_limit}, TPM={self.tpm_limit}")
        logger.info("WebSocket connection will be established when first audio is processed")

    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, VolcengineRealtimeConfig):
            handler_config = VolcengineRealtimeConfig()
        context = VolcengineRealtimeContext(session_context.session_info.session_id)
        context.shared_states = session_context.shared_states
        return context
    
    def start_context(self, session_context, handler_context):
        pass

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):

        context = cast(VolcengineRealtimeContext, context)
        logger.info(f"[DEBUG] Volcengine handler received input type: {inputs.type}, expected: {ChatDataType.HUMAN_AUDIO}")
        logger.info(f"[DEBUG] Type comparison result: {inputs.type == ChatDataType.HUMAN_AUDIO}")
        if inputs.type == ChatDataType.HUMAN_AUDIO:
            audio = inputs.data.get_main_data()
            logger.info(f"[DEBUG] Successfully got audio data from inputs")
        else:
            logger.warning(f"[DEBUG] Volcengine handler skipping non-HUMAN_AUDIO input: {inputs.type}")
            return
        
        logger.info(f"Processing audio input, type: {inputs.type}, data shape: {audio.shape if audio is not None else 'None'}")
        
        # 注释掉WebSocket连接建立逻辑，测试异步问题
        # if not hasattr(self, 'websocket') or self.websocket is None or self.websocket.closed:
        #     try:
        #         # 使用线程来处理异步连接，避免事件循环问题
        #         import threading
        #         import asyncio
        #         
        #         def connect_in_thread():
        #             try:
        #                 asyncio.run(self._connect_websocket())
        #                 logger.info("WebSocket connection established in thread")
        #             except Exception as e:
        #                 logger.error(f"Failed to establish WebSocket connection in thread: {e}")
        #         
        #         # 启动连接线程
        #         connect_thread = threading.Thread(target=connect_in_thread, daemon=True)
        #         connect_thread.start()
        #         connect_thread.join(timeout=10)  # 等待最多10秒
        #         
        #         if connect_thread.is_alive():
        #             logger.error("WebSocket connection timeout")
        #             return
        #             
        #     except Exception as e:
        #         logger.error(f"Failed to establish WebSocket connection: {e}")
        #         return
        logger.info("[TEST] Skipping WebSocket connection for async testing")
        # 注释掉session建立逻辑，测试异步问题
        # elif self.is_connected and (not hasattr(self, 'context') or not self.context or not self.context.session_active):
        #     logger.info("WebSocket connected but no active session, starting new session")
        #     try:
        #         import threading
        #         import asyncio
        #         
        #         def start_session_in_thread():
        #             try:
        #                 asyncio.run(self._send_start_session())
        #                 logger.info("New session started successfully")
        #             except Exception as e:
        #                 logger.error(f"Error starting new session in thread: {e}")
        #         
        #         # 启动session线程
        #         session_thread = threading.Thread(target=start_session_in_thread, daemon=True)
        #         session_thread.start()
        #         session_thread.join(timeout=5)  # 等待最多5秒
        #         
        #         if session_thread.is_alive():
        #             logger.error("Start session timeout")
        #             return
        #             
        #     except Exception as e:
        #         logger.error(f"Error starting new session: {e}")
        #         return
        logger.info("[TEST] Skipping session start for async testing")
        
        speech_id = inputs.data.get_meta("speech_id")
        if (speech_id is None):
            speech_id = context.session_id

        if audio is not None:
            audio = audio.squeeze()
            logger.info('audio in')
            
            # 音频格式转换：将float32转换为int16小端序格式以符合火山引擎要求
            if audio.dtype == np.float32:
                # 将float32范围[-1.0, 1.0]转换为int16范围[-32768, 32767]
                audio = np.clip(audio, -1.0, 1.0)
                audio = (audio * 32767).astype(np.int16)
                logger.info(f'Audio format converted from float32 to int16, shape: {audio.shape}')
            elif audio.dtype != np.int16:
                # 其他格式也转换为int16
                audio = audio.astype(np.int16)
                logger.info(f'Audio format converted to int16, shape: {audio.shape}')
            
            # 保留原有的流式音频处理逻辑
            for audio_segment in slice_data(context.audio_slice_context, audio):
                if audio_segment is None or audio_segment.shape[0] == 0:
                    continue
                context.output_audios.append(audio_segment)

        speech_end = inputs.data.get_meta("human_speech_end", False)
        logger.info(f"[DEBUG] Volcengine: Checking speech_end={speech_end}, speech_id={speech_id}")
        logger.info(f"[DEBUG] Volcengine: Input data meta: {inputs.data.metadata}")
        logger.debug(f"DEBUG: speech_end={speech_end}, speech_id={speech_id}")
        
        if speech_end:
            logger.info(f"[DEBUG] Speech end detected for speech_id: {speech_id}")
            
            # 详细检查session状态
            has_self_context = hasattr(self, 'context')
            context_exists = self.context is not None if has_self_context else False
            session_active = self.context.session_active if context_exists else False
            
            logger.info(f"[DEBUG] Session state check: has_self_context={has_self_context}, context_exists={context_exists}, session_active={session_active}")
            
            # 注释掉session结束逻辑，测试异步问题
            # if has_self_context and context_exists and session_active:
            #     logger.info("[DEBUG] All conditions met, starting session finish process")
            #     try:
            #         import threading
            #         import asyncio
            #         
            #         def finish_session_in_thread():
            #             try:
            #                 logger.info("[DEBUG] Starting _send_finish_session in thread")
            #                 asyncio.run(self._send_finish_session())
            #                 logger.info("[DEBUG] Session finished successfully due to speech end")
            #             except Exception as e:
            #                 logger.error(f"[DEBUG] Error finishing session on speech end: {e}")
            #                 import traceback
            #                 logger.error(f"[DEBUG] Traceback: {traceback.format_exc()}")
            #         
            #         # 启动结束session线程
            #         logger.info("[DEBUG] Creating finish session thread")
            #         finish_thread = threading.Thread(target=finish_session_in_thread, daemon=True)
            #         finish_thread.start()
            #         logger.info("[DEBUG] Finish session thread started, waiting for completion")
            #         finish_thread.join(timeout=5)  # 等待最多5秒
            #         
            #         if finish_thread.is_alive():
            #             logger.error("[DEBUG] Finish session timeout after 5 seconds")
            #         else:
            #             logger.info("[DEBUG] Finish session thread completed")
            #             
            #     except Exception as e:
            #         logger.error(f"[DEBUG] Error in finish session thread management: {e}")
            #         import traceback
            #         logger.error(f"[DEBUG] Traceback: {traceback.format_exc()}")
            # else:
            #     logger.warning(f"[DEBUG] Session finish conditions not met: has_self_context={has_self_context}, context_exists={context_exists}, session_active={session_active}")
            logger.info("[TEST] Skipping session finish for async testing")
        
        if not speech_end:
            return

        # 保留原有的音频拼接逻辑
        remainder_audio = context.audio_slice_context.flush()
        if remainder_audio is not None:
            if remainder_audio.shape[0] < context.audio_slice_context.slice_size:
                remainder_audio = np.concatenate(
                    [remainder_audio,
                     np.zeros(shape=(context.audio_slice_context.slice_size - remainder_audio.shape[0]))])
                context.output_audios.append(remainder_audio)
        
        output_audio = np.concatenate(context.output_audios)
        
        # 确保最终音频数据为int16格式（小端序）
        if output_audio.dtype != np.int16:
            if output_audio.dtype == np.float32:
                output_audio = np.clip(output_audio, -1.0, 1.0)
                output_audio = (output_audio * 32767).astype(np.int16)
            else:
                output_audio = output_audio.astype(np.int16)
            logger.info(f'Final audio format ensured as int16, shape: {output_audio.shape}')
        
        if context.audio_dump_file is not None:
            logger.info('dump audio')
            # 写入int16格式的音频数据（小端序字节）
            context.audio_dump_file.write(output_audio.tobytes())

        # 注释掉WebSocket相关逻辑，直接使用模拟处理进行测试
        try:
            # 注释掉WebSocket检查，直接进行模拟处理
            # if self.websocket and not self.websocket.closed:
            #     logger.info(f"WebSocket connection is established and ready for speech_id: {speech_id}")
            #     # TODO: 后续在此处实现音频数据发送和响应处理逻辑
            # else:
            logger.info("[TEST] Using mock processing instead of WebSocket for async testing")
            # 直接使用模拟处理
            asr_result = self._mock_asr_process(output_audio)
            if asr_result:
                # 输出人类语音识别结果
                human_text_def = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
                human_output = DataBundle(human_text_def)
                human_output.set_main_data(asr_result)
                human_output.add_meta('human_text_end', False)
                human_output.add_meta('speech_id', speech_id)
                yield human_output
                
                # 模拟LLM对话结果
                llm_result = self._mock_llm_process(asr_result)
                if llm_result:
                    # 输出AI回复文本
                    avatar_text_def = output_definitions.get(ChatDataType.AVATAR_TEXT).definition
                    avatar_text_output = DataBundle(avatar_text_def)
                    avatar_text_output.set_main_data(llm_result)
                    avatar_text_output.add_meta('avatar_text_end', False)
                    avatar_text_output.add_meta('speech_id', speech_id)
                    yield avatar_text_output
                    
                    # 模拟TTS结果
                    tts_result = self._mock_tts_process(llm_result)
                if tts_result is not None:
                    # 输出AI语音
                    avatar_audio_def = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
                    avatar_audio_output = DataBundle(avatar_audio_def)
                    avatar_audio_output.set_main_data(tts_result)
                    avatar_audio_output.add_meta('avatar_speech_end', False)
                    avatar_audio_output.add_meta('speech_id', speech_id)
                    yield avatar_audio_output
                    
                    # 输出结束标记
                    end_audio_output = DataBundle(avatar_audio_def)
                    end_audio_output.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
                    end_audio_output.add_meta('avatar_speech_end', True)
                    end_audio_output.add_meta('speech_id', speech_id)
                    yield end_audio_output
            
            # 输出人类文本结束标记
            human_end_output = DataBundle(human_text_def)
            human_end_output.set_main_data('')
            human_end_output.add_meta("human_text_end", True)
            human_end_output.add_meta("speech_id", speech_id)
            yield human_end_output
                
        except Exception as e:
            logger.error(f"Volcengine realtime processing error: {e}")
            
        context.output_audios.clear()

    def _mock_asr_process(self, audio_data: np.ndarray) -> str:
        """
        回退ASR处理 - 当WebSocket连接不可用时使用
        """
        logger.warning(f"Using fallback ASR processing for audio data with shape: {audio_data.shape}")
        return "连接失败，这是回退的语音识别结果"
    
    def _mock_llm_process(self, text: str) -> str:
        """
        回退LLM处理 - 当WebSocket连接不可用时使用
        """
        logger.warning(f"Using fallback LLM processing for text: {text}")
        return f"连接失败，收到消息：{text}。这是回退的AI回复。"
    
    def _mock_tts_process(self, text: str) -> np.ndarray:
        """
        回退TTS处理 - 当WebSocket连接不可用时使用
        
        根据TTS配置生成音频数据：
        - 采样率: self.tts_sample_rate (默认24000Hz)
        - 声道数: self.tts_channel (默认1)
        - 格式: self.tts_audio_format (pcm/pcm_s16le)
        - 发音人: self.tts_speaker
        """
        if not self.tts_enabled:
            logger.info("TTS is disabled, returning empty audio")
            return np.zeros(shape=(1, 1), dtype=np.float32)
            
        logger.warning(f"Using fallback TTS processing for text: {text}")
        logger.info(f"TTS config: {self.tts_audio_format}, {self.tts_sample_rate}Hz, {self.tts_channel}ch, speaker: {self.tts_speaker}")
        
        # 生成模拟音频数据 (1秒的静音)
        duration = 1.0
        samples = int(self.tts_sample_rate * duration)
        
        # 根据声道数生成音频
        if self.tts_channel == 1:
            # 单声道
            audio_shape = (1, samples)
        else:
            # 多声道（虽然配置默认为1）
            audio_shape = (self.tts_channel, samples)
            
        return np.zeros(shape=audio_shape, dtype=np.float32)
    
    async def _connect_websocket(self):
        """
        建立WebSocket连接并启动会话
        """
        try:
            # 构建WebSocket连接头部信息
            headers = {
                "X-Api-App-ID": self.app_id,
                "X-Api-Access-Key": self.access_token,
                "X-Api-Resource-Id": "volc.speech.dialog",  # 固定值
                "X-Api-App-Key": "PlgvMymc7f3tQnJ6",  # 固定值
                "X-Api-Connect-Id": self.connect_id,
            }
            
            logger.info(f"Connecting to WebSocket: {self.api_url}")
            logger.info(f"Headers: {headers}")
            
            # 建立WebSocket连接
            self.websocket = await websockets.connect(
                self.api_url,
                additional_headers=headers,
                ping_interval=30,  # 30秒心跳
                ping_timeout=10,   # 10秒超时
                close_timeout=10   # 10秒关闭超时
            )
            
            self.is_connected = True
            
            # 从响应头获取logid
            if hasattr(self.websocket, 'response_headers'):
                self.logid = self.websocket.response_headers.get('X-Tt-Logid')
                if self.logid:
                    logger.info(f"WebSocket connected successfully, logid: {self.logid}")
                else:
                    logger.info("WebSocket connected successfully, no logid received")
            else:
                logger.info("WebSocket connected successfully")
            
            # 发送StartConnection请求
            await self._send_start_connection()
            
            # 发送StartSession请求
            await self._send_start_session()
            
            logger.info("WebSocket connection and session established successfully")
                
        except Exception as e:
            logger.error(f"Failed to connect to WebSocket: {e}")
            self.is_connected = False
            self.websocket = None
            raise
    
    async def _send_start_connection(self):
        """发送StartConnection请求"""
        start_connection_request = bytearray(protocol.generate_header())
        start_connection_request.extend(int(1).to_bytes(4, 'big'))
        payload_bytes = str.encode("{}")
        payload_bytes = gzip.compress(payload_bytes)
        start_connection_request.extend((len(payload_bytes)).to_bytes(4, 'big'))
        start_connection_request.extend(payload_bytes)
        await self.websocket.send(start_connection_request)
        response = await self.websocket.recv()
        result = protocol.parse_response(response)
        logger.info(f"StartConnection response: {result}")
        
        # 处理连接结果
        self._handle_connection_result(result)
        return result
    
    def _handle_connection_result(self, result: dict):
        """处理连接结果"""
        event = result.get('event')
        
        if event == 50:  # ConnectionStarted - 成功建立连接
            logger.info("Connection established successfully")
            session_id = result.get('session_id', '')
            if session_id:
                # 去除可能的字节字符串标记
                if session_id.startswith("b'") and session_id.endswith("'"):
                    session_id = session_id[2:-1]
                self.session_id = session_id
                logger.info(f"Session ID set to: {self.session_id}")
        
        elif event == 51:  # ConnectionFailed - 建立连接失败
            error_msg = "Connection failed"
            payload_msg = result.get('payload_msg', {})
            if isinstance(payload_msg, dict) and 'error' in payload_msg:
                error_msg = f"Connection failed: {payload_msg['error']}"
            logger.error(error_msg)
            raise Exception(error_msg)
        
        elif event == 52:  # ConnectionFinished - 连接结束
            logger.info("Connection finished")
            self.is_connected = False
        
        else:
            logger.warning(f"Unknown connection event: {event}")
    
    async def _send_start_session(self):
        """发送StartSession请求"""
        # 构建会话启动请求参数
        start_session_req = {
            "asr": {
                "extra": {
                    "end_smooth_window_ms": self.config.end_smooth_window_ms,  # 用户停止说话判断时间，范围[500ms, 1500ms]
                },
            },
            "tts": {
                "speaker": self.config.tts_speaker,
                "audio_config": {
                    "channel": self.config.tts_channel,
                    "format": "pcm" if self.config.tts_audio_format == "pcm" else "pcm_s16le",
                    "sample_rate": self.config.tts_sample_rate
                },
            },
            "dialog": {
                "bot_name": self.config.bot_name,  # 基础人设信息，最长20个字符
                "system_role": self.config.system_role,  # 背景人设信息
                "speaking_style": self.config.speaking_style,  # 对话风格配置
                "location": self._build_location_config(),
                "extra": self._build_dialog_extra_config()
            }
        }
        
        # 添加dialog_id（优先使用context中保存的dialog_id，实现上下文连续性）
        dialog_id_to_use = None
        if hasattr(self, 'context') and self.context and self.context.dialog_id:
            dialog_id_to_use = self.context.dialog_id
            logger.info(f"Using saved dialog_id from context: {dialog_id_to_use}")
        elif self.config.dialog_id:
            dialog_id_to_use = self.config.dialog_id
            logger.info(f"Using dialog_id from config: {dialog_id_to_use}")
        
        if dialog_id_to_use:
            start_session_req["dialog"]["dialog_id"] = dialog_id_to_use
        
        payload_bytes = str.encode(json.dumps(start_session_req))
        payload_bytes = gzip.compress(payload_bytes)
        start_session_request = bytearray(protocol.generate_header())
        start_session_request.extend(int(100).to_bytes(4, 'big'))
        start_session_request.extend((len(self.session_id)).to_bytes(4, 'big'))
        start_session_request.extend(str.encode(self.session_id))
        start_session_request.extend((len(payload_bytes)).to_bytes(4, 'big'))
        start_session_request.extend(payload_bytes)
        await self.websocket.send(start_session_request)
        response = await self.websocket.recv()
        result = protocol.parse_response(response)
        logger.info(f"StartSession response: {result}")
        
        # 处理会话结果
        self._handle_session_result(result)
        return result
    
    async def _send_finish_session(self):
        """发送FinishSession请求"""
        logger.info("[DEBUG] _send_finish_session called")
        
        if not self.context:
            logger.warning("[DEBUG] No context available for finish session")
            return
            
        if not self.context.session_active:
            logger.warning("[DEBUG] No active session to finish (session_active=False)")
            return
        
        logger.info("[DEBUG] Starting finish session process")
        
        try:
            # 检查WebSocket连接状态
            if not self.websocket:
                logger.error("[DEBUG] WebSocket is None, cannot send finish session")
                return
                
            if self.websocket.closed:
                logger.error("[DEBUG] WebSocket is closed, cannot send finish session")
                return
            
            logger.info("[DEBUG] WebSocket is available, preparing finish session request")
            
            # 使用官方示例的finish_session实现
            finish_session_request = bytearray(protocol.generate_header())
            finish_session_request.extend(int(102).to_bytes(4, 'big'))
            payload_bytes = str.encode("{}")
            payload_bytes = gzip.compress(payload_bytes)
            finish_session_request.extend((len(self.session_id)).to_bytes(4, 'big'))
            finish_session_request.extend(str.encode(self.session_id))
            finish_session_request.extend((len(payload_bytes)).to_bytes(4, 'big'))
            finish_session_request.extend(payload_bytes)
            
            logger.info(f"[DEBUG] Sending finish session request, session_id: {self.session_id}")
            await self.websocket.send(finish_session_request)
            
            logger.info("[DEBUG] Finish session request sent, waiting for response")
            response = await self.websocket.recv()
            result = protocol.parse_response(response)
            logger.info(f"[DEBUG] FinishSession response received: {result}")
            
            # 标记session为非活跃状态
            self.context.session_active = False
            logger.info("[DEBUG] Session marked as inactive, finish session completed successfully")
            
            return result
        except Exception as e:
            logger.error(f"[DEBUG] Error finishing session: {e}")
            import traceback
            logger.error(f"[DEBUG] Finish session traceback: {traceback.format_exc()}")
            # 即使出错也要标记session为非活跃状态
            if self.context:
                self.context.session_active = False
                logger.info("[DEBUG] Session marked as inactive due to error")
    
    def _handle_session_result(self, result: dict):
        """处理会话结果"""
        event = result.get('event')
        logger.info(f"[DEBUG] _handle_session_result called with event: {event}, result: {result}")
        
        if event == 150:  # SessionStarted - 成功启动会话
            logger.info("[DEBUG] Session started successfully (event 150)")
            # 标记session为活跃状态
            if hasattr(self, 'context') and self.context:
                self.context.session_active = True
                logger.info("[DEBUG] Session marked as active")
            else:
                logger.warning("[DEBUG] Cannot mark session as active - no context available")
            
            payload_msg = result.get('payload_msg', {})
            if isinstance(payload_msg, dict) and 'dialog_id' in payload_msg:
                dialog_id = payload_msg['dialog_id']
                logger.info(f"[DEBUG] Dialog ID received: {dialog_id}")
                # 保存dialog_id到上下文中供后续使用，实现上下文连续性
                if hasattr(self, 'context') and self.context:
                    self.context.dialog_id = dialog_id
                    logger.info(f"[DEBUG] Dialog ID saved to context for future sessions")
        
        elif event == 151:  # SessionFailed - 启动会话失败
            error_msg = "Session failed to start"
            payload_msg = result.get('payload_msg', {})
            if isinstance(payload_msg, dict) and 'error' in payload_msg:
                error_msg = f"Session failed: {payload_msg['error']}"
            logger.error(f"[DEBUG] {error_msg}")
            raise Exception(error_msg)
        
        elif event == 152:  # SessionFinished - 会话结束
            logger.info("[DEBUG] Session finished successfully (event 152)")
            # 标记session为非活跃状态
            if hasattr(self, 'context') and self.context:
                self.context.session_active = False
                logger.info("[DEBUG] Session marked as inactive after finish")
            # 可以在这里进行清理工作
        
        else:
            logger.warning(f"[DEBUG] Unknown session event: {event}, full result: {result}")
    
    def _build_location_config(self) -> dict:
        """构建位置配置"""
        location = {
            "city": self.config.location_city,
            "country": self.config.location_country,
            "country_code": self.config.location_country_code,
        }
        
        # 添加可选字段（如果配置了）
        if self.config.location_longitude is not None:
            location["longitude"] = self.config.location_longitude
        if self.config.location_latitude is not None:
            location["latitude"] = self.config.location_latitude
        if self.config.location_province:
            location["province"] = self.config.location_province
        if self.config.location_district:
            location["district"] = self.config.location_district
        if self.config.location_town:
            location["town"] = self.config.location_town
        if self.config.location_address:
            location["address"] = self.config.location_address
            
        return location
    
    def _build_dialog_extra_config(self) -> dict:
        """构建对话额外配置"""
        extra = {
            "strict_audit": self.config.strict_audit,
            "audit_response": self.config.audit_response,
        }
        
        # 添加联网搜索配置（如果启用了）
        if self.config.enable_volc_websearch:
            extra["enable_volc_websearch"] = True
            extra["volc_websearch_type"] = self.config.volc_websearch_type
            if self.config.volc_websearch_api_key:
                extra["volc_websearch_api_key"] = self.config.volc_websearch_api_key
            extra["volc_websearch_result_count"] = self.config.volc_websearch_result_count
            extra["volc_websearch_no_result_message"] = self.config.volc_websearch_no_result_message
            
        return extra

    async def _send_audio_to_volcengine(self, audio_data: np.ndarray):
        """发送音频数据到火山引擎"""
        if not self.websocket or self.websocket.closed:
            logger.error("WebSocket connection not available")
            return
        
        try:
            # 将numpy数组转换为bytes
            audio_bytes = audio_data.tobytes()
            
            # 构建音频任务请求
            task_request = bytearray(
                protocol.generate_header(message_type=protocol.CLIENT_AUDIO_ONLY_REQUEST,
                                         serial_method=protocol.NO_SERIALIZATION))
            task_request.extend(int(200).to_bytes(4, 'big'))
            task_request.extend((len(self.session_id)).to_bytes(4, 'big'))
            task_request.extend(str.encode(self.session_id))
            payload_bytes = gzip.compress(audio_bytes)
            task_request.extend((len(payload_bytes)).to_bytes(4, 'big'))
            task_request.extend(payload_bytes)
            await self.websocket.send(task_request)
            logger.debug(f"Sent audio data: {len(audio_bytes)} bytes")
        except Exception as e:
            logger.error(f"Failed to send audio data: {e}")
            raise
    
    async def _receive_server_response(self):
        """接收服务器响应"""
        try:
            response = await self.websocket.recv()
            return protocol.parse_response(response)
        except Exception as e:
            logger.error(f"Failed to receive server response: {e}")
            return None
    
    def _process_server_response(self, response_data, speech_id, output_definitions):
        """处理服务器响应数据"""
        if not response_data:
            return
        
        # 解析ASR结果
        if 'asr' in response_data and 'text' in response_data['asr']:
            asr_text = response_data['asr']['text']
            if asr_text:
                # 输出人类语音识别结果
                human_text_def = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
                human_output = DataBundle(human_text_def)
                human_output.set_main_data(asr_text)
                human_output.add_meta('human_text_end', False)
                human_output.add_meta('speech_id', speech_id)
                yield human_output
        
        # 解析对话结果
        if 'dialog' in response_data and 'text' in response_data['dialog']:
            dialog_text = response_data['dialog']['text']
            if dialog_text:
                # 输出AI回复文本
                avatar_text_def = output_definitions.get(ChatDataType.AVATAR_TEXT).definition
                avatar_text_output = DataBundle(avatar_text_def)
                avatar_text_output.set_main_data(dialog_text)
                avatar_text_output.add_meta('avatar_text_end', False)
                avatar_text_output.add_meta('speech_id', speech_id)
                yield avatar_text_output
        
        # 解析TTS音频结果
        if 'tts' in response_data and 'audio' in response_data['tts']:
            tts_audio = response_data['tts']['audio']
            if tts_audio is not None:
                # 输出AI语音
                avatar_audio_def = output_definitions.get(ChatDataType.AVATAR_AUDIO).definition
                avatar_audio_output = DataBundle(avatar_audio_def)
                avatar_audio_output.set_main_data(tts_audio)
                avatar_audio_output.add_meta('avatar_speech_end', False)
                avatar_audio_output.add_meta('speech_id', speech_id)
                yield avatar_audio_output
                
                # 输出结束标记
                end_audio_output = DataBundle(avatar_audio_def)
                end_audio_output.set_main_data(np.zeros(shape=(1, 240), dtype=np.float32))
                end_audio_output.add_meta('avatar_speech_end', True)
                end_audio_output.add_meta('speech_id', speech_id)
                yield end_audio_output
        
        # 输出人类文本结束标记
        if 'asr' in response_data:
            human_text_def = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
            human_end_output = DataBundle(human_text_def)
            human_end_output.set_main_data('')
            human_end_output.add_meta("human_text_end", True)
            human_end_output.add_meta("speech_id", speech_id)
            yield human_end_output

    async def _close_websocket(self):
        """
        关闭WebSocket连接
        """
        if self.websocket and self.is_connected:
            try:
                # 检查当前事件循环是否正在运行
                try:
                    loop = asyncio.get_running_loop()
                    if loop.is_closed():
                        # 事件循环已关闭，直接设置状态
                        logger.warning("Event loop is closed, setting WebSocket state without closing")
                        self.websocket = None
                        self.is_connected = False
                        return
                except RuntimeError:
                    # 没有运行中的事件循环，直接设置状态
                    logger.warning("No running event loop, setting WebSocket state without closing")
                    self.websocket = None
                    self.is_connected = False
                    return
                
                # 发送FinishConnection请求（参照官方示例实现）
                try:
                    finish_connection_request = bytearray(protocol.generate_header())
                    finish_connection_request.extend(int(2).to_bytes(4, 'big'))
                    payload_bytes = str.encode("{}")
                    payload_bytes = gzip.compress(payload_bytes)
                    finish_connection_request.extend((len(payload_bytes)).to_bytes(4, 'big'))
                    finish_connection_request.extend(payload_bytes)
                    await self.websocket.send(finish_connection_request)
                    response = await self.websocket.recv()
                    logger.info(f"FinishConnection response: {protocol.parse_response(response)}")
                except Exception as e:
                    logger.warning(f"Failed to send FinishConnection request: {e}")
                
                await self.websocket.close()
                logger.info("WebSocket connection closed")
            except Exception as e:
                logger.error(f"Error closing WebSocket: {e}")
            finally:
                self.websocket = None
                self.is_connected = False
    
    def destroy_context(self, context: HandlerContext):
        context = cast(VolcengineRealtimeContext, context)
        if context.audio_dump_file:
            context.audio_dump_file.close()
        
        # 注释掉WebSocket关闭逻辑，测试异步问题
        # if self.is_connected:
        #     try:
        #         # 直接设置连接状态为False，避免异步关闭导致的事件循环问题
        #         if self.websocket:
        #             try:
        #                 # 尝试同步关闭WebSocket连接
        #                 import asyncio
        #                 loop = None
        #                 try:
        #                     loop = asyncio.get_running_loop()
        #                 except RuntimeError:
        #                     # 没有运行中的事件循环，创建新的
        #                     pass
        #                 
        #                 if loop and not loop.is_closed():
        #                     # 如果有运行中的事件循环，创建任务
        #                     asyncio.create_task(self._close_websocket())
        #                 else:
        #                     # 直接设置状态，避免异步操作
        #                     self.websocket = None
        #                     self.is_connected = False
        #                     logger.info("WebSocket connection marked as closed")
        #             except Exception as e:
        #                 logger.warning(f"Could not close WebSocket gracefully: {e}")
        #                 # 强制设置状态
        #                 self.websocket = None
        #                 self.is_connected = False
        #                 
        #     except Exception as e:
        #         logger.error(f"Error during WebSocket cleanup: {e}")
        #         # 确保状态被重置
        #         self.websocket = None
        #         self.is_connected = False
        
        logger.info('[TEST] Volcengine realtime context destroyed (async operations disabled)')
