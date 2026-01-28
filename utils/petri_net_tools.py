import argparse
import xml.etree.ElementTree as ET
from typing import List, Optional, Dict, Tuple
from pathlib import Path
from collections import deque
import json
import pickle
import pandas as pd
from tqdm import tqdm
import re
import numpy as np
from multiprocessing import Pool
from functools import partial
import time


class Label:
    def __init__(self, text: str = ""):
        self.text = text
    
    def __repr__(self):
        return f"Label(text='{self.text}')"
    
    def __str__(self):
        return self.text


class Place:
    def __init__(self, id: str, name: Label, initial_marking: int = 0):
        self.id = id
        self.name = name
        self.initial_marking = initial_marking
    
    def __repr__(self):
        return f"Place(id='{self.id}', name={self.name}, initial_marking={self.initial_marking})"


class Transition:
    def __init__(self, id: str, name: Label):
        self.id = id
        self.name = name
    
    def __repr__(self):
        return f"Transition(id='{self.id}', name={self.name})"


class Arc:
    def __init__(self, id: str, source: str, target: str, name: Label):
        self.id = id
        self.source = source
        self.target = target
        self.name = name
    
    def __repr__(self):
        return f"Arc(id='{self.id}', source='{self.source}', target='{self.target}', name={self.name})"


class Marking:
    def __init__(self, vector: List[int] = None, place_count: int = 0):
        if vector is not None:
            self.vector = list(vector)  # 确保是列表类型
        else:
            self.vector = [0] * place_count
    
    def __getitem__(self, index: int) -> int:
        return self.vector[index]
    
    def __setitem__(self, index: int, value: int):
        self.vector[index] = value
    
    def __len__(self) -> int:
        return len(self.vector)
    
    def __repr__(self):
        return f"Marking(vector={self.vector})"
    
    def __str__(self):
        return str(self.vector)
    
    def to_list(self) -> List[int]:
        return self.vector.copy()


class PetriNet:
    def __init__(self, net_id: str = "", net_name: Label = None):
        self.net_id = net_id
        self.net_name = net_name if net_name is not None else Label()
        self.places: List[Place] = []
        self.transitions: List[Transition] = []
        self.arcs: List[Arc] = []
        self.initial_marking: Optional[Marking] = None  
        self.final_markings: List[Marking] = []  
        
        self._transition_by_name: Optional[Dict[str, Transition]] = None
        self._transition_by_id: Optional[Dict[str, Transition]] = None
        self._place_by_id: Optional[Dict[str, Place]] = None
        self._place_index_dict: Optional[Dict[str, int]] = None
        self._preset_cache: Optional[Dict[str, List]] = None
        self._postset_cache: Optional[Dict[str, List]] = None
        self._indices_built = False
    
    def add_place(self, place: Place):
        self.places.append(place)
    
    def add_transition(self, transition: Transition):
        self.transitions.append(transition)
    
    def add_arc(self, arc: Arc):
        self.arcs.append(arc)
    
    def build_indices(self):
        if self._indices_built:
            return
        
        self._transition_by_name = {t.name.text: t for t in self.transitions}
        
        self._transition_by_id = {t.id: t for t in self.transitions}
        
        self._place_by_id = {p.id: p for p in self.places}
        
        self._place_index_dict = {p.id: i for i, p in enumerate(self.places)}
        
        self._preset_cache = {}
        self._postset_cache = {}
        
        all_elements = [(p.id, p) for p in self.places] + [(t.id, t) for t in self.transitions]
        
        for element_id, element in all_elements:
            self._preset_cache[element_id] = self._compute_preset_uncached(element_id)
            self._postset_cache[element_id] = self._compute_postset_uncached(element_id)
        
        self._indices_built = True
    
    def _compute_preset_uncached(self, element_id: str) -> List:
        preset = []
        for arc in self.arcs:
            if arc.target == element_id:
                source_id = arc.source
                for place in self.places:
                    if place.id == source_id:
                        preset.append(place)
                        break
                else:
                    for transition in self.transitions:
                        if transition.id == source_id:
                            preset.append(transition)
                            break
        return preset
    
    def _compute_postset_uncached(self, element_id: str) -> List:
        postset = []
        for arc in self.arcs:
            if arc.source == element_id:
                target_id = arc.target
                for place in self.places:
                    if place.id == target_id:
                        postset.append(place)
                        break
                else:
                    for transition in self.transitions:
                        if transition.id == target_id:
                            postset.append(transition)
                            break
        return postset
    
    def get_place_by_id(self, place_id: str) -> Optional[Place]:
        if self._place_by_id is not None:
            return self._place_by_id.get(place_id)
        for place in self.places:
            if place.id == place_id:
                return place
        return None
    
    def get_transition_by_id(self, transition_id: str) -> Optional[Transition]:
        if self._transition_by_id is not None:
            return self._transition_by_id.get(transition_id)
        for transition in self.transitions:
            if transition.id == transition_id:
                return transition
        return None
    
    def get_transition_by_name(self, transition_name: str) -> Optional[Transition]:
        if self._transition_by_name is not None:
            return self._transition_by_name.get(transition_name)
        for transition in self.transitions:
            if transition.name.text == transition_name:
                return transition
        return None
    
    def get_place_index(self, place_id: str) -> Optional[int]:
        if self._place_index_dict is not None:
            return self._place_index_dict.get(place_id)
        for i, place in enumerate(self.places):
            if place.id == place_id:
                return i
        return None
    
    def get_preset(self, element_id: str) -> List:
        if self._preset_cache is not None and element_id in self._preset_cache:
            return self._preset_cache[element_id]
        
        return self._compute_preset_uncached(element_id)
    
    def get_postset(self, element_id: str) -> List:
        if self._postset_cache is not None and element_id in self._postset_cache:
            return self._postset_cache[element_id]
        
        return self._compute_postset_uncached(element_id)
    
    def __repr__(self):
        return (f"PetriNet(net_id='{self.net_id}', net_name={self.net_name}, "
                f"places={len(self.places)}, transitions={len(self.transitions)}, "
                f"arcs={len(self.arcs)})")


def _extract_text_from_element(element: ET.Element, default: str = "") -> str:
    text_elem = element.find('text')
    if text_elem is not None and text_elem.text is not None:
        return text_elem.text.strip()
    return default


def _parse_label(element: ET.Element) -> Label:
    name_elem = element.find('name')
    if name_elem is not None:
        text = _extract_text_from_element(name_elem)
        return Label(text)
    return Label()


def _parse_place(place_elem: ET.Element) -> Place:
    place_id = place_elem.get('id', '')
    name = _parse_label(place_elem)
    
    initial_marking = 0
    initial_marking_elem = place_elem.find('initialMarking')
    if initial_marking_elem is not None:
        text = _extract_text_from_element(initial_marking_elem, "0")
        try:
            initial_marking = int(text)
        except ValueError:
            initial_marking = 0
    
    return Place(place_id, name, initial_marking)


def _parse_transition(transition_elem: ET.Element) -> Transition:
    transition_id = transition_elem.get('id', '')
    name = _parse_label(transition_elem)
    
    return Transition(transition_id, name)


def _parse_arc(arc_elem: ET.Element) -> Arc:
    arc_id = arc_elem.get('id', '')
    source = arc_elem.get('source', '')
    target = arc_elem.get('target', '')
    name = _parse_label(arc_elem)
    
    return Arc(arc_id, source, target, name)


def _parse_marking(marking_elem: ET.Element, petri_net: PetriNet) -> Marking:
    marking_vector = [0] * len(petri_net.places)

    for place_elem in marking_elem.findall('place'):
        place_idref = place_elem.get('idref', '')
        place_index = petri_net.get_place_index(place_idref)
        
        if place_index is not None:
            text = _extract_text_from_element(place_elem, "0")
            try:
                token_count = int(text)
                marking_vector[place_index] = token_count
            except ValueError:
                marking_vector[place_index] = 0
    
    return Marking(vector=marking_vector)


def read_pnml(file_path: str) -> PetriNet:
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except ET.ParseError as e:
        raise ET.ParseError(f"XML解析失败: {e}")
    
    net_elem = root.find('.//net')
    if net_elem is None:
        raise ValueError("未找到net元素")
    
    net_id = net_elem.get('id', '')
    net_name = _parse_label(net_elem)
    petri_net = PetriNet(net_id, net_name)
    
    page_elem = root.find('.//page')
    if page_elem is None:
        page_elem = net_elem
    
    for place_elem in page_elem.findall('.//place'):
        place = _parse_place(place_elem)
        petri_net.add_place(place)
    
    for transition_elem in page_elem.findall('.//transition'):
        transition = _parse_transition(transition_elem)
        petri_net.add_transition(transition)
    
    for arc_elem in page_elem.findall('.//arc'):
        arc = _parse_arc(arc_elem)
        petri_net.add_arc(arc)
    
    initial_vector = [place.initial_marking for place in petri_net.places]
    petri_net.initial_marking = Marking(vector=initial_vector)
    
    finalmarkings_elem = root.find('.//finalmarkings')
    if finalmarkings_elem is not None:
        for marking_elem in finalmarkings_elem.findall('marking'):
            marking = _parse_marking(marking_elem, petri_net)
            petri_net.final_markings.append(marking)
    
    petri_net.build_indices()
    
    return petri_net


def _load_y_word_dict(metadata_path: str) -> Dict[str, int]:
    
    metadata_file = Path(metadata_path)
    if not metadata_file.exists():
        raise FileNotFoundError(f"metadata.json文件不存在: {metadata_path}")
    
    with open(metadata_file, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    if 'y_word_dict' not in metadata:
        raise ValueError(f"metadata.json中未找到y_word_dict字段")
    
    return metadata['y_word_dict']


def _is_implicit_transition(transition: Transition, y_word_dict: Dict[str, int]) -> bool:
    transition_name = transition.name.text
    return transition_name not in y_word_dict

_implicit_transitions_cache: Dict[int, List[Transition]] = {}


def _get_implicit_transitions_cached(petri_net: PetriNet, y_word_dict: Dict[str, int]) -> List[Transition]:
    cache_key = id(petri_net)
    if cache_key not in _implicit_transitions_cache:
        _implicit_transitions_cache[cache_key] = [
            t for t in petri_net.transitions 
            if _is_implicit_transition(t, y_word_dict)
        ]
    return _implicit_transitions_cache[cache_key]


def _is_transition_enabled(petri_net: PetriNet, transition: Transition, marking) -> bool:
    preset = petri_net.get_preset(transition.id)
    
    for element in preset:
        if isinstance(element, Place):
            place_index = petri_net.get_place_index(element.id)
            if place_index is not None:
                if marking[place_index] < 1:
                    return False
    return True


def _fire_transition(petri_net: PetriNet, transition: Transition, m_vector, v_vector, 
                     record_violations: bool = True) -> None:
    preset = petri_net.get_preset(transition.id)
    postset = petri_net.get_postset(transition.id)
    
    # 处理前集库所
    for element in preset:
        if isinstance(element, Place):
            place_index = petri_net.get_place_index(element.id)
            if place_index is not None:
                if m_vector[place_index] >= 1:
                    # Token充足：消耗token
                    m_vector[place_index] -= 1
                else:
                    # Token缺失：记录违规（如果允许）
                    if record_violations:
                        v_vector[place_index] += 1
    
    # 处理后集库所
    for element in postset:
        if isinstance(element, Place):
            place_index = petri_net.get_place_index(element.id)
            if place_index is not None:
                # 生产token
                m_vector[place_index] += 1

def _find_implicit_sequence(petri_net: PetriNet, target_transition: Transition,
    current_marking, y_word_dict: Dict[str, int],
    max_depth: Optional[int] = 200,
    timeout: Optional[float] = 60
) -> Optional[List[Transition]]:
    implicit_transitions = _get_implicit_transitions_cached(petri_net, y_word_dict)
    if not implicit_transitions:
        return None

    start_time = time.monotonic() if timeout is not None else None

    if isinstance(current_marking, np.ndarray):
        initial_marking = current_marking.copy()
    else:
        initial_marking = np.array(current_marking, dtype=np.int32)

    if _is_transition_enabled(petri_net, target_transition, initial_marking):
        return []

    _pre_idx_cache: Dict[str, List[int]] = {}
    _post_idx_cache: Dict[str, List[int]] = {}
    _producers_cache: Dict[int, List[Transition]] = {}

    _implicit_id_set = {t.id for t in implicit_transitions}

    def _check_timeout() -> bool:
        return start_time is not None and (time.monotonic() - start_time) > timeout

    def _get_pre_indices(t: Transition) -> List[int]:
        tid = t.id
        if tid in _pre_idx_cache:
            return _pre_idx_cache[tid]
        preset = petri_net.get_preset(tid)
        idxs: List[int] = []
        for e in preset:
            if isinstance(e, Place):
                pi = petri_net.get_place_index(e.id)
                if pi is not None:
                    idxs.append(pi)
        _pre_idx_cache[tid] = idxs
        return idxs

    def _get_post_indices(t: Transition) -> List[int]:
        tid = t.id
        if tid in _post_idx_cache:
            return _post_idx_cache[tid]
        postset = petri_net.get_postset(tid)
        idxs: List[int] = []
        for e in postset:
            if isinstance(e, Place):
                pi = petri_net.get_place_index(e.id)
                if pi is not None:
                    idxs.append(pi)
        _post_idx_cache[tid] = idxs
        return idxs

    def _enabled_fast(t: Transition, m: np.ndarray) -> bool:
        for pi in _get_pre_indices(t):
            if m[pi] < 1:
                return False
        return True

    def _fire_fast(t: Transition, m: np.ndarray) -> None:
        # 仅用于“已使能”的隐式变迁，因此不记录违规、不做缺 token 保护
        for pi in _get_pre_indices(t):
            m[pi] -= 1
        for pi in _get_post_indices(t):
            m[pi] += 1

    def _undo_fast(t: Transition, m: np.ndarray) -> None:
        # 回滚 _fire_fast 的影响
        for pi in _get_post_indices(t):
            m[pi] -= 1
        for pi in _get_pre_indices(t):
            m[pi] += 1

    def _get_implicit_producers(place_index: int) -> List[Transition]:
        if place_index in _producers_cache:
            return _producers_cache[place_index]
        place_id = petri_net.places[place_index].id
        preset = petri_net.get_preset(place_id)  # 指向该库所的前集元素（一般是变迁）
        producers: List[Transition] = []
        for e in preset:
            if isinstance(e, Transition) and e.id in _implicit_id_set:
                producers.append(e)
        _producers_cache[place_index] = producers
        return producers

    # --------- 回溯构造（DFS + 回滚） ----------
    working_marking = initial_marking.copy()
    plan: List[Transition] = []
    fired_once: set[str] = set()      # “循环不超过1次”：隐式变迁最多触发一次
    expanding: set[str] = set()       # 防止递归自环

    # 尝试次数：允许对同一个目标变迁做 2 轮“补 token”，对应“循环不要超过 1 次”
    # 例如：补 token 的某次触发会消耗其他输入 token，需要再补一轮。
    def _ensure_enabled(t: Transition, depth: int) -> bool:
        if _check_timeout():
            return False
        if max_depth is not None and len(plan) > max_depth:
            print("超出最大搜索空间！")
            return False
        if _enabled_fast(t, working_marking):
            return True

        # 避免结构循环无限递归（同一个变迁的依赖展开只做一次）
        if t.id in expanding:
            return False

        expanding.add(t.id)
        try:
            for _attempt in range(2):  # 最多补两轮，循环不超过1次
                if _check_timeout():
                    return False
                if _enabled_fast(t, working_marking):
                    return True

                pre_idxs = _get_pre_indices(t)
                missing_places = [pi for pi in pre_idxs if working_marking[pi] < 1]
                if not missing_places:
                    return True

                progress = False
                
                # 逐缺失库所回溯：T -> pre(T)=place -> pre(place)=transition
                for p_idx in missing_places:
                    if working_marking[p_idx] >= 1:
                        print("working_marking[p_idx] >= 1")
                        continue
                    if _check_timeout():
                        return False

                    producers = _get_implicit_producers(p_idx)
                    if not producers:
                        return False

                    # 轻量启发：优先尝试“已使能”的 producer，其次缺口更少的
                    def _score(tr: Transition) -> tuple:
                        enabled = _enabled_fast(tr, working_marking)
                        miss = 0
                        for pi2 in _get_pre_indices(tr):
                            if working_marking[pi2] < 1:
                                miss += 1
                        return (0 if enabled else 1, miss, len(_get_pre_indices(tr)))

                    producers_sorted = sorted(producers, key=_score)

                    solved_this_place = False
                    # 为了效率，限制每个缺口最多尝试前 K 个候选（避免分支爆炸）
                    K = 10
                    for tr in producers_sorted[:K]:
                        if _check_timeout():
                            return False
                        # “循环不超过1次”：同一个隐式变迁最多触发一次
                        if tr.id in fired_once:
                            continue

                        # 递归确保 producer 本身可使能
                        snap_len = len(plan)
                        snap_mark = working_marking.copy()
                        snap_fired = set(fired_once)

                        ok = _ensure_enabled(tr, depth + 1)
                        if ok and _enabled_fast(tr, working_marking):
                            if max_depth is not None and len(plan) >= max_depth:
                                print("超出最大搜索空间-no room to append another transition！")
                                return False  # no room to append another transition
                            # 触发该隐式变迁，产生 token 到 p_idx（以及其它后集）
                            _fire_fast(tr, working_marking)
                            plan.append(tr)
                            fired_once.add(tr.id)

                            # 触发后应当对当前缺口有所改善；若没有改善，则回滚换候选
                            if working_marking[p_idx] >= 1:
                                solved_this_place = True
                                progress = True
                                break

                        # 回滚
                        working_marking[:] = snap_mark
                        del plan[snap_len:]
                        fired_once.clear()
                        fired_once.update(snap_fired)

                    if not solved_this_place:
                        return False

                # 若这一轮没有任何进展，直接失败，避免空转
                if not progress:
                    return False

            return _enabled_fast(t, working_marking)
        finally:
            expanding.remove(t.id)

    ok = _ensure_enabled(target_transition, depth=0)
    if not ok:
        return None

    # --------- 最终验证（要求 5）：触发 plan 后确实使能 target ----------
    verify_marking = initial_marking.copy()
    for tr in plan:
        # plan 中理论上全是隐式变迁
        if tr.id not in _implicit_id_set:
            return None
        if not _enabled_fast(tr, verify_marking):
            return None
        # 触发
        for pi in _get_pre_indices(tr):
            verify_marking[pi] -= 1
        for pi in _get_post_indices(tr):
            verify_marking[pi] += 1

    if _enabled_fast(target_transition, verify_marking):
        return plan

    return None

def compute_markings_from_prefix(petri_net: PetriNet, prefix: str, metadata_path: Optional[str] = None, 
                                use_numpy: bool = True) -> tuple[Marking, Marking]:
    """
    根据事件序列（前缀）计算标识M和违规标识V（考虑隐式变迁）
    优化6：使用NumPy加速向量操作
    
    算法步骤：
    1. 初始化：m_p = M_init（初始标识），v_p = 0
    2. 对于前缀中的每个显式事件（变迁t）：
       a. 检查t是否使能（所有输入库所都有token）
       b. 如果未使能：
          - 使用BFS在隐式变迁子网中搜索最短序列，使t使能
          - 如果找到序列，触发这些隐式变迁，更新标识M
          - 如果找不到序列：
             * 对于所有缺失token的输入库所，v_p = v_p + 1
             * 但仍然执行t的输出token生产
       c. 如果使能（或找不到隐式序列后）：
          - 对于前集库所p ∈ ·t：
            * 如果 m_p ≥ 1: m_p ← m_p - 1
            * 如果 m_p = 0: v_p ← v_p + 1
          - 对于后集库所p ∈ t·：
            * m_p ← m_p + 1
    
    参数:
        petri_net: PetriNet对象
        prefix: 事件序列字符串，空格分隔的事件名称（例如："Assign_seriousness Take_in_charge_ticket"）
        metadata_path: metadata.json文件的路径。如果为None，则使用默认路径。
        use_numpy: 是否使用NumPy数组加速（默认True）
    返回:
        (标识M, 违规标识V) 元组，两个都是Marking对象
    """

    if metadata_path is None:
        raise ValueError("metadata_path参数必须提供")

    y_word_dict = _load_y_word_dict(metadata_path)

    # Step 1: 初始化
    if petri_net.initial_marking is None:
        raise ValueError("PetriNet没有初始标识")
    
    # 优化6：使用NumPy数组进行向量操作
    if use_numpy:
        m_vector = np.array(petri_net.initial_marking.to_list(), dtype=np.int32)
        v_vector = np.zeros(len(petri_net.places), dtype=np.int32)
    else:
        m_vector = petri_net.initial_marking.to_list()
        v_vector = [0] * len(petri_net.places)
    
    # Step 2: 遍历前缀中的每个显式事件
    if prefix.strip():  # 如果前缀不为空
        events = prefix.strip().split()
        
        for event_name in events:
            # 根据事件名称查找对应的变迁
            transition = petri_net.get_transition_by_name(event_name)
            
            if transition is None:
                # 如果找不到对应的变迁，跳过该事件
                continue
            
            # 跳过隐式变迁（前缀中应该只包含显式事件）
            if _is_implicit_transition(transition, y_word_dict):
                continue
            
            # 检查是否使能
            is_enabled = _is_transition_enabled(petri_net, transition, m_vector)
            
            if not is_enabled:
                # 如果未使能，尝试通过隐式变迁序列使能
                implicit_sequence = _find_implicit_sequence(petri_net, transition, m_vector, y_word_dict)
                
                if implicit_sequence is not None:
                    # 找到了隐式变迁序列，触发它们
                    for implicit_t in implicit_sequence:
                        _fire_transition(petri_net, implicit_t, m_vector, v_vector, record_violations=False)
                else:
                    # 找不到隐式变迁序列，记录违规
                    preset = petri_net.get_preset(transition.id)
                    for element in preset:
                        if isinstance(element, Place):
                            place_index = petri_net.get_place_index(element.id)
                            if place_index is not None:
                                if m_vector[place_index] == 0:
                                    v_vector[place_index] += 1
            
            # 触发显式事件（无论是否使能，都执行输出token生产）
            _fire_transition(petri_net, transition, m_vector, v_vector, record_violations=True)
    
    # 转换回列表（如果使用了NumPy）
    if use_numpy:
        m_vector = m_vector.tolist()
        v_vector = v_vector.tolist()
    
    # 创建并返回标识M和V
    marking_M = Marking(vector=m_vector)
    marking_V = Marking(vector=v_vector)
    
    return marking_M, marking_V


def compute_markings_from_prefix_with_cache(
    petri_net: PetriNet, 
    prefix: str, 
    metadata_path: str,
    cache: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    use_numpy: bool = True
) -> tuple[Marking, Marking]:
    """
    带缓存的前缀标识计算（优化1：前缀增量计算）
    
    使用缓存来避免重复计算相同的前缀，并利用子前缀的计算结果
    
    参数:
        petri_net: PetriNet对象
        prefix: 事件序列字符串
        metadata_path: metadata.json文件路径
        cache: 缓存字典（key: prefix字符串, value: (M向量, V向量)的numpy数组）
        use_numpy: 是否使用NumPy（默认True）
    
    返回:
        (标识M, 违规标识V) 元组
    """
    # 如果没有提供缓存，直接计算
    if cache is None:
        return compute_markings_from_prefix(petri_net, prefix, metadata_path, use_numpy)
    
    # 检查缓存
    if prefix in cache:
        m_array, v_array = cache[prefix]
        return Marking(vector=m_array.tolist()), Marking(vector=v_array.tolist())
    
    # 尝试利用最长子前缀的缓存
    if prefix.strip():
        events = prefix.strip().split()
        
        # 查找最长的已缓存子前缀
        best_cached_idx = -1
        best_cached_prefix = ""
        
        for i in range(len(events) - 1, -1, -1):
            sub_prefix = " ".join(events[:i])
            if sub_prefix in cache:
                best_cached_idx = i
                best_cached_prefix = sub_prefix
                break
        
        if best_cached_idx >= 0:
            # 从缓存的状态继续计算
            m_array, v_array = cache[best_cached_prefix]
            m_vector = m_array.copy()
            v_vector = v_array.copy()
            
            # 只计算剩余的事件
            y_word_dict = _load_y_word_dict(metadata_path)
            remaining_events = events[best_cached_idx:]
            
            for event_name in remaining_events:
                transition = petri_net.get_transition_by_name(event_name)
                
                if transition is None:
                    continue
                
                if _is_implicit_transition(transition, y_word_dict):
                    continue
                
                is_enabled = _is_transition_enabled(petri_net, transition, m_vector)
                
                if not is_enabled:
                    implicit_sequence = _find_implicit_sequence(petri_net, transition, m_vector, y_word_dict)
                    
                    if implicit_sequence is not None:
                        for implicit_t in implicit_sequence:
                            _fire_transition(petri_net, implicit_t, m_vector, v_vector, record_violations=False)
                    else:
                        preset = petri_net.get_preset(transition.id)
                        for element in preset:
                            if isinstance(element, Place):
                                place_index = petri_net.get_place_index(element.id)
                                if place_index is not None:
                                    if m_vector[place_index] == 0:
                                        v_vector[place_index] += 1
                
                _fire_transition(petri_net, transition, m_vector, v_vector, record_violations=True)
            
            # 保存到缓存
            cache[prefix] = (m_vector.copy(), v_vector.copy())
            
            return Marking(vector=m_vector.tolist()), Marking(vector=v_vector.tolist())
    
    # 如果没有找到子前缀缓存，完整计算
    M, V = compute_markings_from_prefix(petri_net, prefix, metadata_path, use_numpy)
    
    # 保存到缓存
    if use_numpy:
        cache[prefix] = (np.array(M.to_list(), dtype=np.int32), np.array(V.to_list(), dtype=np.int32))
    
    return M, V


def compute_markings_batch(
    petri_net: PetriNet,
    prefixes: List[str],
    metadata_path: str,
    use_cache: bool = True,
    use_numpy: bool = True
) -> List[Tuple[Marking, Marking]]:
    """
    批量计算标识（优化1：使用缓存加速）
    
    对一批前缀计算标识，使用缓存避免重复计算
    
    参数:
        petri_net: PetriNet对象
        prefixes: 前缀字符串列表
        metadata_path: metadata.json文件路径
        use_cache: 是否使用缓存（默认True）
        use_numpy: 是否使用NumPy（默认True）
    
    返回:
        (M, V)元组的列表
    """
    results = []
    cache = {} if use_cache else None
    
    for prefix in tqdm(prefixes, desc="计算标识"):
        M, V = compute_markings_from_prefix_with_cache(
            petri_net, prefix, metadata_path, cache, use_numpy
        )
        results.append((M, V))
    
    return results


def _compute_single_marking_worker(args):
    """
    工作函数，用于并行计算单个前缀的标识（优化3）
    
    参数:
        args: (petri_net, prefix, metadata_path) 元组
    
    返回:
        (M, V) 元组或None（如果出错）
    """
    petri_net, prefix, metadata_path = args
    try:
        M, V = compute_markings_from_prefix(petri_net, prefix, metadata_path, use_numpy=True)
        return (M.to_list(), V.to_list())
    except Exception as e:
        print(f"警告: 计算 prefix '{prefix}' 时出错: {e}")
        return None


def compute_markings_parallel(
    petri_net: PetriNet,
    prefixes: List[str],
    metadata_path: str,
    n_workers: int = 4
) -> List[Tuple[Marking, Marking]]:
    """
    并行计算标识（优化3）
    
    注意：由于需要序列化PetriNet对象，并行计算可能不会总是更快
    适用于大量独立前缀的场景
    
    参数:
        petri_net: PetriNet对象
        prefixes: 前缀字符串列表
        metadata_path: metadata.json文件路径
        n_workers: 工作进程数（默认4）
    
    返回:
        (M, V)元组的列表
    """
    # 准备参数
    args_list = [(petri_net, prefix, metadata_path) for prefix in prefixes]
    
    results = []
    with Pool(n_workers) as pool:
        for result in tqdm(pool.imap(_compute_single_marking_worker, args_list), 
                          total=len(prefixes), desc="并行计算标识"):
            if result is not None:
                m_list, v_list = result
                results.append((Marking(vector=m_list), Marking(vector=v_list)))
            else:
                # 出错时使用全0向量
                place_count = len(petri_net.places)
                results.append((Marking(place_count=place_count), Marking(place_count=place_count)))
    
    return results


def get_petri_net_combo_name(part_id: int) -> str:
    """
    根据 part_id 获取对应的 petri_net combo_name
    
    参数:
        part_id: part编号 (1-5)
    
    返回:
        combo_name字符串，用于构建petri_net文件路径
    """
    mapping = {
        1: "part_2_5",
        2: "part_1_part_3_5",
        3: "part_1_2_part_4_5",
        4: "part_1_3_part_5",
        5: "part_1_4"
    }
    if part_id not in mapping:
        raise ValueError(f"part_id 必须在 1-5 之间，当前为 {part_id}")
    return mapping[part_id]


def parse_petri_net_filename(filename: str) -> List[int]:
    """
    从petri_net文件名解析出对应的part编号列表
    
    例如：
    - "part_2_5.pnml" -> [2, 3, 4, 5]  (排除1)
    - "part_1_part_3_5.pnml" -> [1, 3, 4, 5]  (排除2)
    - "part_1_2_part_4_5.pnml" -> [1, 2, 4, 5]  (排除3)
    - "part_1_3_part_5.pnml" -> [1, 2, 3, 5]  (排除4)
    - "part_1_4.pnml" -> [1, 2, 3, 4]  (排除5)
    
    参数:
        filename: petri_net文件名（如 "part_2_5.pnml"）
    
    返回:
        part编号列表
    """
    # 移除扩展名
    name = filename.replace(".pnml", "").replace(".csv", "")
    
    # 提取所有数字
    numbers = re.findall(r'\d+', name)
    numbers = [int(n) for n in numbers]
    
    if not numbers:
        raise ValueError(f"无法从文件名 {filename} 中解析出part编号")
    
    # 根据文件名模式判断
    if "part_2_5" in name:
        # part_2_5 -> [2, 3, 4, 5]
        return [2, 3, 4, 5]
    elif "part_1_part_3_5" in name:
        # part_1_part_3_5 -> [1, 3, 4, 5]
        return [1, 3, 4, 5]
    elif "part_1_2_part_4_5" in name:
        # part_1_2_part_4_5 -> [1, 2, 4, 5]
        return [1, 2, 4, 5]
    elif "part_1_3_part_5" in name:
        # part_1_3_part_5 -> [1, 2, 3, 5]
        return [1, 2, 3, 5]
    elif "part_1_4" in name:
        # part_1_4 -> [1, 2, 3, 4]
        return [1, 2, 3, 4]
    else:
        # 通用解析：假设文件名包含所有part编号
        # 如果只有两个数字，假设是范围
        if len(numbers) == 2:
            start, end = numbers
            return list(range(start, end + 1))
        else:
            # 返回所有找到的数字
            return sorted(set(numbers))


def compute_markings_for_train_test(dataset_name: str, pnml_file: Optional[str] = None, 
                                   use_parallel: bool = False, n_workers: int = 4) -> None:
    """
    根据petri_net文件计算标识并保存到marking文件夹（已优化版本）
    
    算法步骤：
    1. 扫描petri_net文件夹中的所有.pnml文件（或使用指定的文件）
    2. 从文件名解析出对应的part编号列表
    3. 读取这些part的train_test数据并合并
    4. 为每一行的prefix计算标识M和V（使用缓存和NumPy加速）
    5. 保存到marking文件夹，文件名与petri_net文件名对应（.pnml -> .csv）
    6. 字段顺序：Case id, M, V, prefix, k, next_act
    
    优化说明：
    - 优化1：前缀增量计算缓存（避免重复计算相同前缀）
    - 优化2：预构建索引（加速查找操作）
    - 优化4：缓存隐式变迁列表
    - 优化6：使用NumPy加速向量操作
    
    参数:
        dataset_name: 数据集名称（如 'helpdesk' 或 'env_permit'）
        pnml_file: 要处理的petri_net文件名（如 "part_2_5.pnml"）。如果为None，则处理所有.pnml文件
        use_parallel: 是否使用并行计算（默认False，因为缓存通常更快）
        n_workers: 并行工作进程数（默认4，仅在use_parallel=True时有效）
    """
    dataset_dir = Path("data/datasets") / dataset_name
    train_test_dir = dataset_dir / "processed" / "train_test"
    metadata_path = dataset_dir / "processed" / "metadata.json"
    petri_net_dir = dataset_dir / "petri_net"
    marking_dir = dataset_dir / "marking"
    
    # 检查必要的目录和文件
    if not train_test_dir.is_dir():
        raise FileNotFoundError(f"未找到 train_test 文件夹: {train_test_dir}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"未找到 metadata.json 文件: {metadata_path}")
    if not petri_net_dir.is_dir():
        raise FileNotFoundError(f"未找到 petri_net 文件夹: {petri_net_dir}")
    
    # 创建marking文件夹
    marking_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定要处理的pnml文件列表
    if pnml_file is not None:
        pnml_files = [Path(pnml_file)]
    else:
        # 扫描所有.pnml文件
        pnml_files = list(petri_net_dir.glob("*.pnml"))
    
    if not pnml_files:
        print(f"警告: 在 {petri_net_dir} 中未找到.pnml文件")
        return
    
    # 处理每个pnml文件
    for pnml_path in pnml_files:
        pnml_filename = pnml_path.name
        print(f"\n处理 Petri Net 文件: {pnml_filename}")
        
        # 从文件名解析出对应的part编号列表
        try:
            part_ids = parse_petri_net_filename(pnml_filename)
            print(f"  对应的 part 编号: {part_ids}")
        except Exception as e:
            print(f"  错误: 解析文件名失败 - {e}")
            continue
        
        # 读取对应的train_test数据并合并
        dfs = []
        for pid in part_ids:
            csv_path = train_test_dir / f"part_{pid}.csv"
            if not csv_path.is_file():
                print(f"  警告: 未找到文件 {csv_path}，跳过 part_{pid}")
                continue
            
            df = pd.read_csv(csv_path)
            dfs.append(df)
            print(f"  读取 part_{pid}.csv: {len(df)} 行")
        
        if not dfs:
            print(f"  警告: 没有找到任何对应的train_test数据，跳过")
            continue
        
        # 合并所有DataFrame
        combined_df = pd.concat(dfs, ignore_index=True)
        print(f"  合并后共 {len(combined_df)} 行数据")
        
        # 读取Petri Net
        print(f"  读取 Petri Net: {pnml_path}")
        try:
            petri_net = read_pnml(str(pnml_path))
            print(f"  Petri Net 信息: {len(petri_net.places)} 个库所, {len(petri_net.transitions)} 个变迁")
        except Exception as e:
            print(f"  错误: 读取 Petri Net 失败 - {e}")
            continue
        
        # 计算标识（使用优化1：缓存）
        marking_M_list = []
        marking_V_list = []
        
        print(f"  开始计算标识（使用缓存优化）...")
        start_time = time.time()
        
        # 使用缓存批量计算
        cache = {}
        for idx, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc=f"  {pnml_filename}"):
            prefix = row["prefix"]
            
            try:
                M, V = compute_markings_from_prefix_with_cache(
                    petri_net, 
                    prefix, 
                    str(metadata_path),
                    cache=cache,
                    use_numpy=True
                )
                
                # 将标识向量转换为字符串（用空格分隔）
                marking_M_str = " ".join(map(str, M.to_list()))
                marking_V_str = " ".join(map(str, V.to_list()))
                
                marking_M_list.append(marking_M_str)
                marking_V_list.append(marking_V_str)
                
            except Exception as e:
                print(f"\n  警告: 计算 prefix '{prefix}' 的标识时出错: {e}")
                # 如果出错，使用全0向量
                place_count = len(petri_net.places)
                marking_M_list.append(" ".join(["0"] * place_count))
                marking_V_list.append(" ".join(["0"] * place_count))
        
        elapsed_time = time.time() - start_time
        print(f"  计算完成，耗时: {elapsed_time:.2f}秒，缓存命中率: {len(cache)}/{len(combined_df)}")
        
        # 构建新的DataFrame，字段顺序：Case id, M, V, prefix, k, next_act
        result_df = pd.DataFrame({
            "Case id": combined_df["Case id"],
            "M": marking_M_list,
            "V": marking_V_list,
            "prefix": combined_df["prefix"],
            "k": combined_df["k"],
            "next_act": combined_df["next_act"]
        })
        
        # 生成输出文件名（与pnml文件名对应，.pnml -> .csv）
        output_filename = pnml_path.stem + ".csv"
        output_path = marking_dir / output_filename
        
        # 保存到marking文件夹
        result_df.to_csv(output_path, index=False)
        print(f"  已保存标识文件: {output_path}")
        print(f"  共 {len(result_df)} 行，标识维度: {len(petri_net.places)}")


def compute_markings_for_test_parts(dataset_name: str, part_id: Optional[int] = None,
                                   use_parallel: bool = False, n_workers: int = 4) -> None:
    """
    为每个测试集（train_test中的每个part）计算标识并保存（已优化版本）
    
    算法步骤：
    1. 遍历train_test文件夹中的每个part文件（part_1.csv 到 part_5.csv）
    2. 根据part编号确定对应的petri_net文件（使用get_petri_net_combo_name）
    3. 为每一行的prefix计算标识M和V（使用缓存和NumPy加速）
    4. 保存到marking文件夹，文件名为part_X.csv
    5. 字段顺序：Case id, M, V, prefix, k, next_act
    
    优化说明：
    - 优化1：前缀增量计算缓存（避免重复计算相同前缀）
    - 优化2：预构建索引（加速查找操作）
    - 优化4：缓存隐式变迁列表
    - 优化6：使用NumPy加速向量操作
    
    参数:
        dataset_name: 数据集名称（如 'helpdesk' 或 'env_permit'）
        part_id: 要处理的 part 编号 (1-5)。如果为 None，则处理所有 part
        use_parallel: 是否使用并行计算（默认False，因为缓存通常更快）
        n_workers: 并行工作进程数（默认4，仅在use_parallel=True时有效）
    """
    dataset_dir = Path("data/datasets") / dataset_name
    train_test_dir = dataset_dir / "processed" / "train_test"
    metadata_path = dataset_dir / "processed" / "metadata.json"
    petri_net_dir = dataset_dir / "petri_net"
    marking_dir = dataset_dir / "marking"
    
    # 检查必要的目录和文件
    if not train_test_dir.is_dir():
        raise FileNotFoundError(f"未找到 train_test 文件夹: {train_test_dir}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"未找到 metadata.json 文件: {metadata_path}")
    if not petri_net_dir.is_dir():
        raise FileNotFoundError(f"未找到 petri_net 文件夹: {petri_net_dir}")
    
    # 创建marking文件夹
    marking_dir.mkdir(parents=True, exist_ok=True)
    
    # 确定要处理的 part 列表
    if part_id is not None:
        if part_id < 1 or part_id > 5:
            raise ValueError(f"part_id 必须在 1-5 之间，当前为 {part_id}")
        part_ids = [part_id]
    else:
        part_ids = [1, 2, 3, 4, 5]
    
    # 处理每个 part
    for pid in part_ids:
        print(f"\n处理测试集 part_{pid}...")
        
        # 读取 train_test CSV 文件
        csv_path = train_test_dir / f"part_{pid}.csv"
        if not csv_path.is_file():
            print(f"  警告: 未找到文件 {csv_path}，跳过")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"  读取到 {len(df)} 行数据")
        
        # 检查输出文件是否已存在
        output_path = marking_dir / f"part_{pid}.csv"
        if output_path.is_file():
            print(f"  警告: 输出文件 {output_path} 已存在，覆盖！")
            
        
        # 获取对应的 petri_net 文件
        combo_name = get_petri_net_combo_name(pid)
        pnml_file = petri_net_dir / f"{combo_name}.pnml"
        
        if not pnml_file.is_file():
            print(f"  警告: 未找到 petri_net 文件 {pnml_file}，跳过")
            continue
        
        # 读取 Petri Net
        print(f"  读取 Petri Net: {pnml_file}")
        try:
            petri_net = read_pnml(str(pnml_file))
            print(f"  Petri Net 信息: {len(petri_net.places)} 个库所, {len(petri_net.transitions)} 个变迁")
        except Exception as e:
            print(f"  错误: 读取 Petri Net 失败 - {e}")
            continue
        
        # 计算标识（使用优化1：缓存）
        marking_M_list = []
        marking_V_list = []
        
        print(f"  开始计算标识（使用缓存优化）...")
        start_time = time.time()
        
        # 使用缓存批量计算
        cache = {}
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"  part_{pid}"):
            prefix = row["prefix"]
            
            try:
                M, V = compute_markings_from_prefix_with_cache(
                    petri_net, 
                    prefix, 
                    str(metadata_path),
                    cache=cache,
                    use_numpy=True
                )
                
                # 将标识向量转换为字符串（用空格分隔）
                marking_M_str = " ".join(map(str, M.to_list()))
                marking_V_str = " ".join(map(str, V.to_list()))
                
                marking_M_list.append(marking_M_str)
                marking_V_list.append(marking_V_str)
                
            except Exception as e:
                print(f"\n  警告: 计算 prefix '{prefix}' 的标识时出错: {e}")
                # 如果出错，使用全0向量
                place_count = len(petri_net.places)
                marking_M_list.append(" ".join(["0"] * place_count))
                marking_V_list.append(" ".join(["0"] * place_count))
        
        elapsed_time = time.time() - start_time
        print(f"  计算完成，耗时: {elapsed_time:.2f}秒，缓存大小: {len(cache)}")
        
        # 构建新的DataFrame，字段顺序：Case id, M, V, prefix, k, next_act
        result_df = pd.DataFrame({
            "Case id": df["Case id"],
            "M": marking_M_list,
            "V": marking_V_list,
            "prefix": df["prefix"],
            "k": df["k"],
            "next_act": df["next_act"]
        })
        
        # 保存到marking文件夹
        result_df.to_csv(output_path, index=False)
        print(f"  已保存标识文件: {output_path}")
        print(f"  共 {len(result_df)} 行，标识维度: {len(petri_net.places)}")


# 示例使用
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=str, help="dataset name")
    parser.add_argument("--mode", type=str, default="test", 
                       choices=["test", "compute_markings"],
                       help="运行模式: 'test' 测试代码, 'compute_markings' 计算训练/测试集标识")
    parser.add_argument("--pnml", type=str, default=None,
                       help="要处理的petri_net文件名（如 'part_2_5.pnml'），如果不指定则处理所有.pnml文件（仅用于compute_markings模式）")
    parser.add_argument("--part", type=int, default=None,
                       help="要处理的 part 编号 (1-5)，如果不指定则处理所有 part（仅用于compute_test_markings模式）")
    args = parser.parse_args()
    
    if args.mode == "compute_markings":
        # 计算训练集标识模式（根据petri_net文件）
        compute_markings_for_train_test(args.dataset, pnml_file=args.pnml)
        # 计算测试集标识模式（根据part文件）
        compute_markings_for_test_parts(args.dataset, part_id=args.part)
    else:
        # 测试模式（原有代码）
        pnml_file = f"data/datasets/{args.dataset}/petri_net/part_2_5.pnml"
        metadata_path = f"data/datasets/{args.dataset}/processed/metadata.json"
        try:
            petri_net = read_pnml(pnml_file)
            print(f"成功读取Petri Net: {petri_net}")
            
            # 打印初始标识
            if petri_net.initial_marking:
                print(f"\n初始标识: {petri_net.initial_marking}")
                print(f"标识维度: 1*{len(petri_net.initial_marking)}")
            
            # 打印最终标识
            if petri_net.final_markings:
                print(f"\n最终标识数量: {len(petri_net.final_markings)}")
                for i, marking in enumerate(petri_net.final_markings):
                    print(f"  最终标识 {i+1}: {marking}")
            
            # 打印前几个库所、前后集
            print("\n前5个库所、前后集:")
            for place in petri_net.places[:5]:
                print(f"  {place}")
                print("preset: ", petri_net.get_preset(place.id))
                print("postset: ", petri_net.get_postset(place.id))

            
            # 打印前几个变迁、前后集
            print("\n前5个变迁:")
            for transition in petri_net.transitions[:5]:
                print(f"  {transition}")
                print("preset: ", petri_net.get_preset(transition.id))
                print("postset: ", petri_net.get_postset(transition.id))
            
            # 打印前几个弧
            print("\n前5个弧:")
            for arc in petri_net.arcs[:5]:
                print(f"  {arc}")
            

            #print("\n所有库所:")
            #for i, place in enumerate(petri_net.places, start=1):
            #    print(f"{i}. {place.name}")
            M, V = compute_markings_from_prefix(petri_net,
            "Assign_seriousness Take_in_charge_ticket Wait Take_in_charge_ticket Resolve_ticket", metadata_path)
            print("M: ", M)
            print("V: ", V)

            # 测试序列化
            try:
                petri_net = read_pnml("data/datasets/helpdesk/petri_net/part_2_5.pnml")
                serialized = pickle.dumps(petri_net)
                deserialized = pickle.loads(serialized)
                print("✅ PetriNet 可以序列化")
            except Exception as e:
                print(f"❌ PetriNet 无法序列化: {e}")

                
        except Exception as e:
            print(f"错误: {e}")