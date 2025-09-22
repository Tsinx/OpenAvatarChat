

import re
from typing import Dict, Optional, cast
from loguru import logger
import numpy as np
from pydantic import BaseModel, Field
from abc import ABC
import os
import torch
import wave
import dashscope
import tempfile
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry
from chat_engine.contexts.session_context import SessionContext

from engine_utils.directory_info import DirectoryInfo
from engine_utils.general_slicer import SliceContext, slice_data


class Qwen3ASRFlashConfig(HandlerBaseConfigModel, BaseModel):
    model_name: str = Field(default="Qwen/Qwen2.5-Audio-7B-Instruct")


class Qwen3ASRFlashContext(HandlerContext):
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

        self.dump_audio = True
        self.audio_dump_file = None
        if self.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(),
                                          "dump_talk_audio.pcm")
            self.audio_dump_file = open(dump_file_path, "wb")
        self.shared_states = None


class HandlerQwen3ASRFlash(HandlerBase, ABC):
    def __init__(self):
        super().__init__()

        self.model_name = 'Qwen/Qwen2.5-Audio-7B-Instruct'

        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(
            name="ASR_Qwen3_Flash",
            config_model=Qwen3ASRFlashConfig,
        )

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        definition = DataBundleDefinition()
        definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, 24000))
        inputs = {
            ChatDataType.HUMAN_AUDIO: HandlerDataInfo(
                type=ChatDataType.HUMAN_AUDIO,
            )
        }
        outputs = {
            ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                type=ChatDataType.HUMAN_TEXT,
                definition=definition,
            )
        }
        return HandlerDetail(
            inputs=inputs, outputs=outputs,
        )

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[BaseModel] = None):
        if isinstance(handler_config, Qwen3ASRFlashConfig):
            self.model_name = handler_config.model_name
        
        # 检查DASHSCOPE_API_KEY环境变量
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            logger.warning("DASHSCOPE_API_KEY not found in environment variables")
        else:
            logger.info("Qwen3 ASR Flash handler loaded successfully")

    def create_context(self, session_context, handler_config=None):
        if not isinstance(handler_config, Qwen3ASRFlashConfig):
            handler_config = Qwen3ASRFlashConfig()
        context = Qwen3ASRFlashContext(session_context.session_info.session_id)
        context.shared_states = session_context.shared_states
        return context
    
    def start_context(self, session_context, handler_context):
        pass

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):

        output_definition = output_definitions.get(ChatDataType.HUMAN_TEXT).definition
        context = cast(Qwen3ASRFlashContext, context)
        if inputs.type == ChatDataType.HUMAN_AUDIO:
            audio = inputs.data.get_main_data()
        else:
            return
        speech_id = inputs.data.get_meta("speech_id")
        if (speech_id is None):
            speech_id = context.session_id

        if audio is not None:
            audio = audio.squeeze()

            logger.info('audio in')
            for audio_segment in slice_data(context.audio_slice_context, audio):
                if audio_segment is None or audio_segment.shape[0] == 0:
                    continue
                context.output_audios.append(audio_segment)

        speech_end = inputs.data.get_meta("human_speech_end", False)
        if not speech_end:
            return

        # prefill remainder audio in slice context
        remainder_audio = context.audio_slice_context.flush()
        if remainder_audio is not None:
            if remainder_audio.shape[0] < context.audio_slice_context.slice_size:
                remainder_audio = np.concatenate(
                    [remainder_audio,
                     np.zeros(shape=(context.audio_slice_context.slice_size - remainder_audio.shape[0]))])
                context.output_audios.append(remainder_audio)
        output_audio = np.concatenate(context.output_audios)
        if context.audio_dump_file is not None:
            logger.info('saving audio as 16KHz mono WAV format')
            
            # 确保音频数据是16位整数格式
            if output_audio.dtype != np.int16:
                # 如果是浮点数，先归一化到[-1, 1]范围，然后转换为16位整数
                if output_audio.dtype in [np.float32, np.float64]:
                    output_audio = np.clip(output_audio, -1.0, 1.0)
                    output_audio = (output_audio * 32767).astype(np.int16)
                else:
                    output_audio = output_audio.astype(np.int16)
            
            # 获取保存文件的绝对路径
            audio_file_path = os.path.abspath(context.audio_dump_file.name)
            
            # 关闭原有的文件句柄
            context.audio_dump_file.close()
            
            # 使用wave库保存为16KHz单声道WAV格式
            with wave.open(audio_file_path, 'wb') as wav_file:
                wav_file.setnchannels(1)  # 单声道
                wav_file.setsampwidth(2)  # 16位 = 2字节
                wav_file.setframerate(16000)  # 16KHz采样率
                wav_file.writeframes(output_audio.tobytes())
            
            logger.info(f'audio saved to: {audio_file_path}')
            
            # 使用qwen3-asr-flash进行语音识别
            try:
                messages = [
                    {
                        "role": "system",
                        "content": [
                            # 此处用于配置定制化识别的Context
                            {"text": "本次语音识别的话题与港口物流相关。对话内容可能涉及以下专业领域和术语：\n1. 航运相关：船舶、货轮、集装箱船、散货船、油轮、港口停泊、航线、船期\n2. 港口设施：码头、泊位、堆场、仓库、集装箱堆场、散货堆场、液体货物储罐\n3. 装卸设备：岸桥、门机、龙门吊、正面吊、叉车、牵引车、拖车、输送带\n4. 货物类型：集装箱、散货、件杂货、液体货物、危险品、冷藏货物\n5. 物流操作：装船、卸船、转运、仓储、配送、报关、检验检疫\n6. 港口管理：调度、排班、作业计划、安全管理、环保要求\n请在识别过程中特别注意这些专业术语的准确性，确保正确识别相关的设备名称、操作流程和技术参数。"},
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"audio": audio_file_path},
                        ]
                    }
                ]
                
                response = dashscope.MultiModalConversation.call(
                    api_key=os.getenv("DASHSCOPE_API_KEY"),
                    model="qwen3-asr-flash",
                    messages=messages,
                    result_format="message",
                    asr_options={
                        "enable_lid": True,
                        "enable_itn": False
                    }
                )
                
                logger.info(f"Qwen3 ASR Flash response: {response}")
                
                if response.status_code == 200:
                    output_text = response.output.choices[0].message.content[0]['text']
                else:
                    logger.error(f"ASR API call failed: {response}")
                    output_text = ""
                    
            except Exception as e:
                logger.error(f"Error calling Qwen3 ASR Flash API: {e}")
                output_text = ""
        else:
            # 如果没有音频dump文件，创建临时文件进行ASR
            try:
                # 确保音频数据是16位整数格式
                if output_audio.dtype != np.int16:
                    if output_audio.dtype in [np.float32, np.float64]:
                        output_audio = np.clip(output_audio, -1.0, 1.0)
                        output_audio = (output_audio * 32767).astype(np.int16)
                    else:
                        output_audio = output_audio.astype(np.int16)
                
                # 创建临时WAV文件
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                    temp_audio_path = temp_file.name
                
                # 保存为WAV格式
                with wave.open(temp_audio_path, 'wb') as wav_file:
                    wav_file.setnchannels(1)  # 单声道
                    wav_file.setsampwidth(2)  # 16位 = 2字节
                    wav_file.setframerate(16000)  # 16KHz采样率
                    wav_file.writeframes(output_audio.tobytes())
                
                messages = [
                    {
                        "role": "system",
                        "content": [
                            {"text": ""},
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"audio": temp_audio_path},
                        ]
                    }
                ]
                
                response = dashscope.MultiModalConversation.call(
                    api_key=os.getenv("DASHSCOPE_API_KEY"),
                    model="qwen3-asr-flash",
                    messages=messages,
                    result_format="message",
                    asr_options={
                        "enable_lid": True,
                        "enable_itn": False
                    }
                )
                
                logger.info(f"Qwen3 ASR Flash response: {response}")
                
                if response.status_code == 200:
                    output_text = response.output.choices[0].message.content[0]['text']
                else:
                    logger.error(f"ASR API call failed: {response}")
                    output_text = ""
                
                # 清理临时文件
                try:
                    os.unlink(temp_audio_path)
                except:
                    pass
                    
            except Exception as e:
                logger.error(f"Error calling Qwen3 ASR Flash API: {e}")
                output_text = ""

        context.output_audios.clear()
        if len(output_text) == 0:
            # 如果 ASR 识别结果为空，则需要重新开启vad
            context.shared_states.enable_vad = True
            return
        output = DataBundle(output_definition)
        output.set_main_data(output_text)
        output.add_meta('human_text_end', False)
        output.add_meta('speech_id', speech_id)
        yield output

        end_output = DataBundle(output_definition)
        end_output.set_main_data('')
        end_output.add_meta("human_text_end", True)
        end_output.add_meta("speech_id", speech_id)
        yield end_output

    def destroy_context(self, context: HandlerContext):
        pass
