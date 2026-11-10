"""将唯一来源 data/ 收入 wheel；源码运行和已安装运行共用同一JSON内容。"""
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithData(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "data"
        target = Path(self.build_lib) / "skyrme_nm" / "data"
        shutil.copytree(source, target, dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildWithData})
