# Copyright (c) 2026-2027 zh
"""内容：实例化分层配置，并序列化公开配置字段。"""

import inspect
from copy import deepcopy


class BaseConfig:
    def __init__(self):
        self.init_member_classes(self)

    @classmethod
    def init_member_classes(cls, obj):
        for key in dir(obj):
            if key.startswith("__") or key == "__class__":
                continue
            value = getattr(obj, key)
            if inspect.isclass(value):
                instance = value()
                setattr(obj, key, instance)
                cls.init_member_classes(instance)
            elif isinstance(value, (dict, list, set)):
                setattr(obj, key, deepcopy(value))

    def to_dict(self):
        def _to_dict(obj):
            res = {}
            for k in dir(obj):
                if k.startswith("_"):
                    continue
                v = getattr(obj, k)
                if callable(v):
                    continue
                if type(v).__module__ == type(obj).__module__:
                    res[k] = _to_dict(v)
                else:
                    res[k] = v
            return res
        return _to_dict(self)
