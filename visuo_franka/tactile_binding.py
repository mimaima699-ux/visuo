"""Explicit wiring changes; logical pad identity stays separate from board ports."""
import json
from pathlib import Path


def validate_binding(mapping):
    if not isinstance(mapping, dict) or set(mapping) != {'13', '17'}:
        raise ValueError('接口映射必须明确包含原逻辑侧13和17')
    values = [mapping[key] for key in ('13', '17')]
    if any(type(i) is not int or not 0 <= i < 20 for i in values) or len(set(values)) != 2:
        raise ValueError('接口映射需要两个不同的实际手指接口编号（0–19）')
    return dict(mapping)


def load_binding(path, metadata):
    if path is None:
        mapping = {'13': 13, '17': 17}
    else:
        document = json.loads(Path(path).read_text(encoding='utf-8'))
        if (document.get('schema') != 'visuo-tactile-interface-map-v1' or
                document.get('physical_identity_verified') is not True):
            raise ValueError('换接口必须提供已独立按压核对的物理侧映射')
        if document.get('firmware') != metadata.get('firmware'):
            raise ValueError('接口映射的通信板固件与当前不一致')
        mapping = validate_binding(document.get('logical_to_physical'))
    counts = {m['index']: m['point_count'] for m in metadata['modules']}
    if (metadata['module_indices'] != sorted(mapping.values()) or
            counts != {i: 135 for i in mapping.values()}):
        raise ValueError('当前硬件与接口映射不符，需要两个已核对模块、每块135点')
    return mapping


def logical_modules(modules, mapping):
    """Preserve real register provenance while using existing pad geometry slots."""
    validate_binding(mapping)
    if set(modules) != {str(i) for i in mapping.values()}:
        raise ValueError('实际接口数据与配置不完整或不一致')
    return {key: dict(modules[str(index)], source_module_id=index)
            for key, index in mapping.items()}
