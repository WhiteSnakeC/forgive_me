import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from email.header import Header
from typing import List, Union, Optional, Dict, Any
import logging
from dataclasses import dataclass
from pathlib import Path
import json
import time
import argparse
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class EmailConfig:
    """邮件配置数据类"""
    smtp_server: str = "smtp.163.com"
    smtp_port: int = 465        # 163邮箱推荐使用465端口SSL
    sender_email: str = "chen1333319514@163.com"
    sender_password: str = "JGegTL2PJTws7YfU"   # 163邮箱使用授权码，非登录密码
    use_ssl: bool = True
    timeout: int = 30

class EmailAttachment:
    """邮件附件类"""
    def __init__(self, file_path: Union[str, Path], 
                 filename: Optional[str] = None,
                 content_type: Optional[str] = None):
        self.file_path = Path(file_path)
        self.filename = filename or self.file_path.name
        self.content_type = content_type or self._guess_content_type()
    
    # indicate function return str type data
    def _guess_content_type(self) -> str:
        """根据文件扩展名猜测内容类型"""
        ext = self.file_path.suffix.lower()
        content_types = {
            '.txt': 'text/plain',
            '.csv': 'text/csv',
            '.pdf': 'application/pdf',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            '.xls': 'application/vnd.ms-excel',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.zip': 'application/zip',
            '.json': 'application/json',
        }
        return content_types.get(ext, 'application/octet-stream')

class AdvancedEmailSender:
    """高级邮件发送器"""
    
    def __init__(self, config: EmailConfig):
        self.config = config
        self._connection = None
        self._connect_time = None
        self._max_idle_time = 300  # 最大空闲时间（秒）
        
    def _ensure_connection(self) -> bool:
        """确保SMTP连接有效"""
        now = time.time()
        
        if self._connection is None:
            return self._connect()
        
        # 检查连接是否过期
        if self._connect_time and (now - self._connect_time > self._max_idle_time):
            logger.info("连接已过期，重新连接...")
            self._disconnect()
            return self._connect()
        
        try:
            # 测试连接是否仍然有效
            self._connection.noop()
            return True
        except:
            logger.warning("连接无效，尝试重新连接...")
            return self._connect()
    
    def _connect(self) -> bool:
        """建立SMTP连接"""
        try:
            context = ssl.create_default_context()
            
            if self.config.use_ssl:
                self._connection = smtplib.SMTP_SSL(
                    self.config.smtp_server,
                    self.config.smtp_port,
                    context=context,
                    timeout=self.config.timeout
                )
            else:
                self._connection = smtplib.SMTP(
                    self.config.smtp_server,
                    self.config.smtp_port,
                    timeout=self.config.timeout
                )
                self._connection.starttls(context=context)
            
            self._connection.login(
                self.config.sender_email,
                self.config.sender_password
            )
            
            self._connect_time = time.time()
            logger.info("SMTP连接成功")
            return True
            
        except Exception as e:
            logger.error(f"SMTP连接失败: {e}")
            self._connection = None
            return False
    
    def _disconnect(self):
        """断开SMTP连接"""
        if self._connection:
            try:
                self._connection.quit()
            except:
                pass
            finally:
                self._connection = None
    
    def send(
        self,
        to_emails: Union[str, List[str]],
        subject: str,
        content: str,
        attachments: Optional[List[EmailAttachment]] = None,
        cc_emails: Optional[Union[str, List[str]]] = None,
        bcc_emails: Optional[Union[str, List[str]]] = None,
        content_type: str = "html",  # "html" 或 "plain"
        charset: str = "utf-8",
        priority: str = "normal"  # "high", "normal", "low"
    ) -> Dict[str, Any]:
        """
        发送邮件
        
        Args:
            to_emails: 收件人邮箱（单个或多个）
            subject: 邮件主题
            content: 邮件内容
            attachments: 附件列表
            cc_emails: 抄送邮箱
            bcc_emails: 密送邮箱
            content_type: 内容类型
            charset: 字符编码
            priority: 邮件优先级
            
        Returns:
            发送结果字典
        """
        # 标准化收件人列表
        if isinstance(to_emails, str):
            to_emails = [to_emails]
        
        # 创建邮件
        msg = MIMEMultipart()
        msg['From'] = self.config.sender_email
        msg['To'] = ', '.join(to_emails)
        msg['Subject'] = Header(subject, charset)
        msg['Date'] = datetime.now().strftime('%a, %d %b %Y %H:%M:%S %z')
        
        # 设置优先级
        priority_map = {
            "high": "1",
            "normal": "3",
            "low": "5"
        }
        msg['X-Priority'] = priority_map.get(priority, "3")
        
        # 添加抄送和密送
        if cc_emails:
            if isinstance(cc_emails, str):
                cc_emails = [cc_emails]
            msg['Cc'] = ', '.join(cc_emails)
            to_emails.extend(cc_emails)
        
        if bcc_emails:
            if isinstance(bcc_emails, str):
                bcc_emails = [bcc_emails]
            msg['Bcc'] = ', '.join(bcc_emails)
            to_emails.extend(bcc_emails)
        
        # 添加邮件正文
        mime_type = 'html' if content_type == 'html' else 'plain'
        msg.attach(MIMEText(content, mime_type, charset))
        
        # 添加附件
        if attachments:
            for attachment in attachments:
                try:
                    with open(attachment.file_path, 'rb') as f:
                        part = MIMEApplication(
                            f.read(),
                            Name=attachment.filename
                        )
                    
                    part['Content-Disposition'] = f'attachment; filename="{attachment.filename}"'
                    part['Content-Type'] = f'{attachment.content_type}; name="{attachment.filename}"'
                    
                    msg.attach(part)
                    logger.info(f"添加附件: {attachment.filename}")
                    
                except Exception as e:
                    logger.error(f"添加附件失败 {attachment.file_path}: {e}")
        
        # 发送邮件
        try:
            if not self._ensure_connection():
                return {
                    "success": False,
                    "error": "SMTP连接失败",
                    "timestamp": datetime.now().isoformat()
                }
            
            self._connection.sendmail(
                self.config.sender_email,
                to_emails,
                msg.as_string()
            )
            
            logger.info(f"邮件发送成功: {subject}")
            return {
                "success": True,
                "message": "邮件发送成功",
                "recipients": to_emails,
                "subject": subject,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"邮件发送失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def __del__(self):
        """析构函数，确保连接关闭"""
        self._disconnect()

class ProgramMonitor:
    """程序监控器，用于跟踪程序运行状态"""
    
    def __init__(self, email_sender: AdvancedEmailSender):
        self.email_sender = email_sender
        self.start_time = None
        self.program_name = None
        self.metadata = {}
        
    def start_monitoring(self, program_name: str, **metadata):
        """开始监控程序"""
        self.start_time = time.time()
        self.program_name = program_name
        self.metadata = metadata
        logger.info(f"开始监控程序: {program_name}")
    
    def send_completion_notification(
        self,
        to_emails: Union[str, List[str]],
        status: str = "success",  # "success", "error", "warning"
        error_info: Optional[Dict] = None,
        custom_message: Optional[str] = None,
        include_stats: bool = True
    ) -> Dict[str, Any]:
        """发送程序完成通知"""
        
        if self.start_time is None:
            logger.warning("监控未启动，无法发送通知")
            return {"success": False, "error": "监控未启动"}
        
        # 计算运行时间
        run_time = time.time() - self.start_time
        
        # 构建邮件内容
        status_emoji = {
            "success": "✅",
            "error": "❌",
            "warning": "⚠️"
        }.get(status, "📧")
        
        subject = f"{status_emoji} {self.program_name} 运行{('成功' if status == 'success' else '失败')}"
        
        # 构建HTML内容
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; }}
                .status {{ font-size: 24px; font-weight: bold; margin: 10px 0; }}
                .success {{ color: #28a745; }}
                .error {{ color: #dc3545; }}
                .warning {{ color: #ffc107; }}
                .details {{ background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin-top: 20px; }}
                .detail-row {{ display: flex; justify-content: space-between; margin: 5px 0; }}
                .detail-label {{ font-weight: bold; }}
                .footer {{ margin-top: 30px; padding-top: 20px; border-top: 1px solid #eee; font-size: 12px; color: #666; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h2>程序运行通知</h2>
                </div>
                
                <div class="status {status}">
                    {status_emoji} 程序运行{('成功' if status == 'success' else '失败')}
                </div>
                
                <div class="details">
                    <h3>运行详情</h3>
        """
        
        if include_stats:
            html_content += f"""
                    <div class="detail-row">
                        <span class="detail-label">程序名称:</span>
                        <span>{self.program_name}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">运行状态:</span>
                        <span>{status}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">运行时间:</span>
                        <span>{run_time:.2f} 秒</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">开始时间:</span>
                        <span>{datetime.fromtimestamp(self.start_time).strftime('%Y-%m-%d %H:%M:%S')}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">完成时间:</span>
                        <span>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
                    </div>
            """
        
        if self.metadata:
            html_content += '<div class="detail-row"><strong>附加信息:</strong></div>'
            for key, value in self.metadata.items():
                html_content += f"""
                    <div class="detail-row">
                        <span class="detail-label">{key}:</span>
                        <span>{value}</span>
                    </div>
                """
        
        if error_info:
            html_content += f"""
                    <div class="detail-row">
                        <span class="detail-label">错误类型:</span>
                        <span>{error_info.get('type', 'Unknown')}</span>
                    </div>
                    <div class="detail-row">
                        <span class="detail-label">错误信息:</span>
                        <span style="color: #dc3545;">{error_info.get('message', 'Unknown')}</span>
                    </div>
            """
        
        if custom_message:
            html_content += f"""
                    <div class="detail-row">
                        <span class="detail-label">自定义消息:</span>
                        <span>{custom_message}</span>
                    </div>
            """
        
        html_content += """
                </div>
                
                <div class="footer">
                    <p>此邮件由程序自动发送，请勿回复。</p>
                    <p>发送时间: {}</p>
                </div>
            </div>
        </body>
        </html>
        """.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        # 确定邮件优先级
        priority = "high" if status == "error" else "normal"
        
        # 发送邮件
        return self.email_sender.send(
            to_emails=to_emails,
            subject=subject,
            content=html_content,
            content_type="html",
            priority=priority
        )

# 装饰器版本
def email_notification(
    to_emails: Union[str, List[str]],
    program_name: str,
    config: EmailConfig,
    on_error_only: bool = False,
    include_traceback: bool = True
):
    """
    装饰器：在函数执行后自动发送邮件通知
    
    Args:
        to_emails: 收件人邮箱
        program_name: 程序名称
        config: 邮箱配置
        on_error_only: 是否仅在出错时发送
        include_traceback: 是否包含错误追踪信息
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            email_sender = AdvancedEmailSender(config)
            monitor = ProgramMonitor(email_sender)
            
            monitor.start_monitoring(
                program_name=program_name,
                function_name=func.__name__,
                args=str(args),
                kwargs=str(kwargs)
            )
            
            try:
                result = func(*args, **kwargs)
                
                if not on_error_only:
                    monitor.send_completion_notification(
                        to_emails=to_emails,
                        status="success",
                        custom_message="函数执行完成"
                    )
                
                return result
                
            except Exception as e:
                import traceback
                
                error_info = {
                    "type": type(e).__name__,
                    "message": str(e)
                }
                
                if include_traceback:
                    error_info["traceback"] = traceback.format_exc()
                
                monitor.send_completion_notification(
                    to_emails=to_emails,
                    status="error",
                    error_info=error_info,
                    custom_message="函数执行失败"
                )
                
                raise e
                
            finally:
                # 清理资源
                del monitor
                del email_sender
        
        return wrapper
    return decorator

# 异步发送版本
class AsyncEmailSender:
    """异步邮件发送器"""
    
    def __init__(self, config: EmailConfig, max_workers: int = 3):
        self.config = config
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.pending_tasks = []
        
    def send_async(self, *args, **kwargs):
        """异步发送邮件"""
        future = self.executor.submit(self._send_sync, *args, **kwargs)
        self.pending_tasks.append(future)
        return future
    
    def _send_sync(self, *args, **kwargs):
        """同步发送（供线程池使用）"""
        sender = AdvancedEmailSender(self.config)
        return sender.send(*args, **kwargs)
    
    def wait_all(self, timeout: Optional[float] = None):
        """等待所有任务完成"""
        results = []
        for future in self.pending_tasks:
            try:
                result = future.result(timeout=timeout)
                results.append(result)
            except Exception as e:
                results.append({"success": False, "error": str(e)})
        
        self.pending_tasks.clear()
        return results
    
    def __del__(self):
        """清理资源"""
        self.executor.shutdown(wait=True)

# 配置文件版本
def load_config_from_file(config_path: Union[str, Path]) -> EmailConfig:
    """从配置文件加载配置"""
    config_path = Path(config_path)
    
    if config_path.suffix == '.json':
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
    else:
        # 尝试其他格式
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
    
    return EmailConfig(**config_data)

def send_email(parser):
    # 1. 基本配置（使用你的163邮箱信息）
    config = EmailConfig(
        sender_email="chen13333319514@163.com",
        sender_password="JGegTL2PJTws7YfU",  # 163邮箱授权码，非登录密码
        smtp_server="smtp.163.com",
        smtp_port=465,
        use_ssl=True
    )
    # 2. 创建发送器
    sender = AdvancedEmailSender(config)
    # 3. 模拟程序运行
    if isinstance(parser, argparse.ArgumentParser):
        sender.send(
            to_emails=parser.to_email,
            subject=parser.subject,
            content=parser.content,
            content_type=parser.content_type,)
    else:
        sender.send(
            to_emails=parser["to_email"],
            subject=parser["subject"],
            content=parser["content"],
            content_type=parser["content_type"],)


# 使用示例
if __name__ == "__main__":
    
    # 1. 基本配置（使用你的163邮箱信息）
    config = EmailConfig(
        sender_email="chen13333319514@163.com",
        sender_password="JGegTL2PJTws7YfU",  # 163邮箱授权码，非登录密码
        smtp_server="smtp.163.com",
        smtp_port=465,
        use_ssl=True
    )
    
    # 2. 创建发送器
    sender = AdvancedEmailSender(config)
    
    # 3. 创建监控器
    # monitor = ProgramMonitor(sender)
    # monitor.start_monitoring(
    #     program_name="程序完成提示",
    #     script_path="/path/to/your/script.py",
    #     version="1.0.0"
    # )
    
    # 4. 模拟程序运行
    sender.send(
        to_emails="whitesnakec@buaa.edu.cn",
        subject="测试邮件",
        content="这是一封测试邮件来自高级邮件发送器。",
        content_type="plain",
    )

    # try:
    #     print("程序开始运行...")
    #     # 你的程序逻辑在这里
    #     import time
    #     time.sleep(2)  # 模拟处理时间
        
    #     # 模拟成功完成
    #     result = monitor.send_completion_notification(
    #         to_emails=["recipient@example.com"],
    #         status="success",
    #         custom_message="数据处理完成，共处理1000条记录",
    #         include_stats=True
    #     )
        
    #     print(f"邮件发送结果: {result}")
        
    # except Exception as e:
    #     # 模拟出错情况
    #     result = monitor.send_completion_notification(
    #         to_emails=["recipient@example.com"],
    #         status="error",
    #         error_info={"type": "RuntimeError", "message": str(e)},
    #         custom_message="程序执行过程中出现错误",
    #         include_stats=True
    #     )
        
    #     print(f"错误邮件发送结果: {result}")
    
    # # 5. 使用装饰器示例
    # @email_notification(
    #     to_emails=["recipient@example.com"],
    #     program_name="数据分析任务",
    #     config=config
    # )
    # def process_data():
    #     """数据处理函数"""
    #     print("处理数据中...")
    #     import random
    #     if random.random() > 0.5:
    #         raise ValueError("模拟随机错误")
    #     return "处理完成"
    
    # # 调用被装饰的函数
    # try:
    #     result = process_data()
    #     print(f"函数结果: {result}")
    # except:
    #     print("函数执行出错，已发送邮件通知")
    
    # # 6. 异步发送示例
    # async_sender = AsyncEmailSender(config)
    
    # # 发送多个邮件（异步）
    # futures = []
    # for i in range(3):
    #     future = async_sender.send_async(
    #         to_emails=["recipient@example.com"],
    #         subject=f"测试邮件 {i+1}",
    #         content=f"这是第 {i+1} 封测试邮件"
    #     )
    #     futures.append(future)
    #     print(f"已提交邮件任务 {i+1}")
    
    # # 等待所有邮件发送完成
    # results = async_sender.wait_all(timeout=60)
    # print(f"所有邮件发送完成，结果: {results}")