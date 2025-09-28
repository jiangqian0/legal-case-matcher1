import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class LegalCaseMatcher:
    def __init__(self, cases_file):
        """
        初始化匹配器
        :param cases_file: 包含法律案例的JSON文件路径
        """
        self.cases_file = cases_file
        self.cases = []
        self.case_texts = []
        self.vectorizer = TfidfVectorizer()
        self.case_vectors = None
        self._load_cases()
        self._prepare_texts()
        self._vectorize_texts()
    
    def _load_cases(self):
        """
        从JSON文件加载案例数据
        """
        with open(self.cases_file, 'r', encoding='utf-8') as f:
            # 读取整个文件内容
            content = f.read()
            
            # 查找所有独立的JSON对象
            # 通过查找 "instruction" 字段来分割案例
            import re
            case_pattern = r'\{\s*"instruction".*?\}\s*(?=\{\s*"instruction"|\Z)'
            case_matches = re.findall(case_pattern, content, re.DOTALL)
            
            # 解析每个案例
            for case_str in case_matches:
                try:
                    case = json.loads(case_str)
                    self.cases.append(case)
                except json.JSONDecodeError as e:
                    print(f"解析案例时出错: {e}")
                    continue
    
    def _prepare_texts(self):
        """
        准备用于计算相似度的文本
        """
        for case in self.cases:
            # 提取案例的关键信息作为文本
            instruction = case.get('instruction', '')
            input_data = case.get('input', {})
            output_data = case.get('output', '')
            
            # 组合所有文本信息
            text_parts = [instruction, output_data]
            
            # 添加input中的各个字段
            for key, value in input_data.items():
                # 清理文本数据，移除特殊字符和多余的空白
                cleaned_value = ' '.join(str(value).split())
                text_parts.append(f"{key}: {cleaned_value}")
            
            # 合并所有文本
            full_text = ' '.join(text_parts)
            # 确保文本不为空
            if full_text.strip():
                self.case_texts.append(full_text)
            else:
                # 如果文本为空，添加一个默认文本
                self.case_texts.append("无可用文本内容")
    
    def _vectorize_texts(self):
        """
        向量化文本数据
        """
        self.case_vectors = self.vectorizer.fit_transform(self.case_texts)
    
    def find_top_k_similar_cases(self, query_text, k=5):
        """
        根据余弦相似度找到最相似的K个案例
        :param query_text: 查询文本
        :param k: 返回的案例数量
        :return: 最相似的K个案例及其相似度分数
        """
        # 向量化查询文本
        query_vector = self.vectorizer.transform([query_text])
        
        # 计算余弦相似度
        similarities = cosine_similarity(query_vector, self.case_vectors).flatten()
        
        # 获取最相似的K个案例的索引
        top_k_indices = np.argsort(similarities)[::-1][:k]
        
        # 返回案例和相似度分数
        results = []
        for i in top_k_indices:
            results.append({
                'case': self.cases[i],
                'similarity': similarities[i]
            })
        
        return results

def main():
    # 创建匹配器实例
    matcher = LegalCaseMatcher('merged_cases.json')
    
    # 获取用户输入的查询文本
    print("请输入您要查询的法律案例描述:")
    query = input()
    
    # 如果用户没有输入任何内容，使用默认示例
    if not query.strip():
        query = """一个关于专利侵权的案例，涉及一家名为Innovatech Solutions Ltd的公司，
        他们声称另一家公司未经许可使用了他们的专利技术。争议焦点在于一种特殊的电子设备制造方法，
        该方法涉及快速调节日期机制。被告通过电商平台销售这些侵权产品。"""
        print("\n使用默认示例查询...")
    
    # 查找最相似的案例
    top_cases = matcher.find_top_k_similar_cases(query, k=5)
    
    # 输出结果
    print("\n最相似的5个案例:")
    for i, result in enumerate(top_cases):
        case = result['case']
        similarity = result['similarity']
        print(f"\n案例 {i+1} (相似度: {similarity:.4f}):")
        print(f"  指令: {case.get('instruction', 'N/A')}")
        
        # 提取关键信息
        input_data = case.get('input', {})
        if '法人' in input_data:
            # 清理法人信息，只显示前两行
            legal_entity_info = input_data['法人']
            legal_entity_lines = legal_entity_info.split('\n')[:2]
            print(f"  法人: {' '.join(legal_entity_lines)}")
        if '客体' in input_data:
            # 清理客体信息，只显示前两行
            object_info = input_data['客体']
            object_lines = object_info.split('\n')[:2]
            print(f"  客体: {' '.join(object_lines)}")


if __name__ == "__main__":
    main()