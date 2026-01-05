# 简单测试脚本，验证提示词管理选项卡功能
import customtkinter as ctk
from ui.settings_window import build_prompts_config_tab

# 创建一个简单的测试窗口
root = ctk.CTk()
root.title("测试提示词管理选项卡")
root.geometry("800x600")

# 创建一个Tabview组件
settings_tabview = ctk.CTkTabview(root)
settings_tabview.pack(fill="both", expand=True, padx=10, pady=10)

# 创建一个模拟的settings_window对象
class MockSettingsWindow:
    def __init__(self):
        self.settings_tabview = settings_tabview

# 创建一个模拟的app_instance对象
class MockAppInstance:
    def __init__(self):
        self.master = root

# 测试构建提示词配置选项卡
settings_window = MockSettingsWindow()
app_instance = MockAppInstance()

try:
    build_prompts_config_tab(settings_window, app_instance)
    print("提示词管理选项卡构建成功！")
    # 运行GUI
    root.mainloop()
except Exception as e:
    print(f"构建失败：{e}")
    import traceback
    traceback.print_exc()
