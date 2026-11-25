"""邮件异常告警模块。

当 worker 进程出现异常（子进程崩溃、取任务异常、atomic_complete 失败等）时，
自动发送告警邮件通知运维人员。

配置项位于 ``pipeline.yaml`` 的 ``alert_mail`` 段::

    alert_mail:
      enabled: true              # 是否启用邮件告警
      smtp_host: smtp.example.com
      smtp_port: 465
      smtp_user: alert@example.com
      smtp_password: "your_password"
      use_ssl: true              # 465 端口用 SSL，587 端口用 STARTTLS
      from_addr: alert@example.com
      to_addrs:                  # 收件人列表
        - ops@example.com
        - dev@example.com
      subject_prefix: "[Pipeline告警]"  # 邮件主题前缀

用法::

    from pipelines.core.alert_mail import MailAlerter

    alerter = MailAlerter.from_config(config.get("alert_mail"))
    if alerter.is_enabled:
        alerter.send_alert("子进程异常崩溃", traceback.format_exc())
"""

from __future__ import annotations

import logging
import smtplib
import ssl
import traceback
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["MailAlerter"]

# 邮件发送超时（秒）
_SMTP_TIMEOUT: float = 15.0


class MailAlerter:
    """邮件告警器。

    通过 SMTP 协议发送异常告警邮件。支持 SSL 和 STARTTLS 两种加密方式。
    配置为 ``enabled: false`` 时所有操作自动跳过。

    Args:
        smtp_host: SMTP 服务器地址。
        smtp_port: SMTP 服务器端口。
        smtp_user: SMTP 登录用户名。
        smtp_password: SMTP 登录密码。
        use_ssl: ``True`` 使用 SSL 直连（通常 465 端口），
            ``False`` 使用 STARTTLS（通常 587 端口）。
        from_addr: 发件人邮箱地址。
        to_addrs: 收件人邮箱地址列表。
        subject_prefix: 邮件主题前缀。
    """

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        use_ssl: bool,
        from_addr: str,
        to_addrs: list[str],
        subject_prefix: str = "[Pipeline告警]",
    ) -> None:
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.use_ssl = use_ssl
        self.from_addr = from_addr
        self.to_addrs = to_addrs
        self.subject_prefix = subject_prefix

    # -------------------- 工厂方法 --------------------

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> MailAlerter:
        """从配置字典构建告警器。

        配置不存在或 ``enabled: false`` 时返回一个禁用状态的实例。

        Args:
            config: ``pipeline.yaml`` 中 ``alert_mail`` 段的配置字典。

        Returns:
            :class:`MailAlerter` 实例（可能处于禁用状态）。
        """
        if not config or not config.get("enabled", False):
            return cls._disabled()

        return cls(
            smtp_host=config["smtp_host"],
            smtp_port=config["smtp_port"],
            smtp_user=config["smtp_user"],
            smtp_password=config["smtp_password"],
            use_ssl=config.get("use_ssl", True),
            from_addr=config["from_addr"],
            to_addrs=config["to_addrs"],
            subject_prefix=config.get("subject_prefix", "[Pipeline告警]"),
        )

    @classmethod
    def _disabled(cls) -> MailAlerter:
        """创建禁用状态的告警器。"""
        return cls(
            smtp_host="",
            smtp_port=0,
            smtp_user="",
            smtp_password="",
            use_ssl=False,
            from_addr="",
            to_addrs=[],
        )

    # -------------------- 属性 --------------------

    @property
    def is_enabled(self) -> bool:
        """是否启用邮件告警。"""
        return bool(self.smtp_host and self.to_addrs)

    # -------------------- 发送 --------------------

    def send_alert(
        self,
        title: str,
        body: str,
        node_ip: str = "",
        pid: int = 0,
    ) -> bool:
        """发送告警邮件。

        发送失败时仅记录日志，不抛出异常，确保不影响主流程。

        Args:
            title: 告警标题（会自动加前缀）。
            body: 告警正文（支持纯文本）。
            node_ip: 触发告警的节点 IP。
            pid: 触发告警的进程 PID。

        Returns:
            ``True`` 发送成功，``False`` 发送失败或未启用。
        """
        if not self.is_enabled:
            return False

        subject = f"{self.subject_prefix} {title}"
        if node_ip or pid:
            body = f"节点: {node_ip}\nPID: {pid}\n{'-' * 60}\n{body}"

        try:
            self._send_smtp(subject, body)
            logger.info("告警邮件已发送: %s", title)
            return True
        except Exception:
            logger.error("告警邮件发送失败: %s", traceback.format_exc(), exc_info=True)
            return False

    # -------------------- SMTP 内部实现 --------------------

    def _send_smtp(self, subject: str, body: str) -> None:
        """通过 SMTP 协议发送邮件。

        Args:
            subject: 邮件主题。
            body: 邮件正文。

        Raises:
            Exception: SMTP 连接或发送失败时抛出。
        """
        msg = MIMEMultipart()
        msg["From"] = self.from_addr
        msg["To"] = ", ".join(self.to_addrs)
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain", "utf-8"))

        if self.use_ssl:
            self._send_ssl(msg)
        else:
            self._send_starttls(msg)

    def _send_ssl(self, msg: MIMEMultipart) -> None:
        """SSL 直连方式发送。"""
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(
            self.smtp_host,
            self.smtp_port,
            context=context,
            timeout=_SMTP_TIMEOUT,
        ) as server:
            server.login(self.smtp_user, self.smtp_password)
            server.sendmail(self.from_addr, self.to_addrs, msg.as_string())

    def _send_starttls(self, msg: MIMEMultipart) -> None:
        """STARTTLS 方式发送。"""
        with smtplib.SMTP(
            self.smtp_host,
            self.smtp_port,
            timeout=_SMTP_TIMEOUT,
        ) as server:
            server.starttls()
            server.login(self.smtp_user, self.smtp_password)
            server.sendmail(self.from_addr, self.to_addrs, msg.as_string())
