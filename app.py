from flask import Flask, render_template, request, jsonify
import json
import os
import requests
from qwen_chat import extract_legal_elements
from legal_case_matcher import LegalCaseMatcher

dir_path = os.path.dirname(os.path.realpath(__file__))
matcher = LegalCaseMatcher(os.path.join(dir_path, 'merged_cases.json'))

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_case():
    try:
        data = request.json
        case_text = data.get('case_text', '')
        
        if not case_text.strip():
            return jsonify({'error': '案例文本不能为空'}), 400
        
        # 提取法律要素
        elements = extract_legal_elements(case_text)
        
        # 准备查询文本
        query_parts = []
        for key, value in elements.items():
            if value and key != "error":
                query_parts.append(f"{key}: {value}")
        query_text = "\n".join(query_parts)
        
        if not query_text.strip():
            query_text = case_text
        
        # 查找相似案例
        similar_cases = matcher.find_top_k_similar_cases(query_text, k=5)
        
        # 清理返回数据
        cleaned_cases = []
        for result in similar_cases:
            case = result['case']
            similarity = result['similarity']
            
            # 提取关键信息
            input_data = case.get('input', {})
            cleaned_input = {}
            
            if '法人' in input_data:
                legal_entity_info = input_data['法人']
                legal_entity_lines = legal_entity_info.split('\n')[:2]
                cleaned_lines = []
                for line in legal_entity_lines:
                    cleaned_line = line.strip()
                    if cleaned_line.startswith('[1]') or cleaned_line.startswith('[2]'):
                        cleaned_line = cleaned_line[3:].strip()
                    if cleaned_line.startswith('"') and cleaned_line.endswith('"'):
                        cleaned_line = cleaned_line[1:-1]
                    cleaned_lines.append(cleaned_line)
                cleaned_input['法人'] = ' '.join(cleaned_lines)
            
            if '客体' in input_data:
                object_info = input_data['客体']
                object_lines = object_info.split('\n')[:3]
                cleaned_lines = []
                for line in object_lines:
                    cleaned_line = line.strip()
                    if cleaned_line.startswith('[1]') or cleaned_line.startswith('[2]') or cleaned_line.startswith('[3]'):
                        cleaned_line = cleaned_line[3:].strip()
                    if cleaned_line.startswith('"') and cleaned_line.endswith('"'):
                        cleaned_line = cleaned_line[1:-1]
                    cleaned_lines.append(cleaned_line)
                if len(cleaned_lines) > 2:
                    cleaned_lines = cleaned_lines[:2]
                cleaned_input['客体'] = ' '.join(cleaned_lines)
            
            cleaned_cases.append({
                'similarity': similarity,
                'instruction': case.get('instruction', 'N/A'),
                'input': cleaned_input
            })
        
        # 调用判决预测函数
        judgment_prediction = predict_judgment(case_text)
        
        return jsonify({
            'elements': elements,
            'similar_cases': cleaned_cases,
            'judgment_prediction': judgment_prediction
        })
    
    except Exception as e:
        return jsonify({'error': f'处理案例时发生错误: {str(e)}'}), 500


def predict_judgment(case_text):
    """调用本地部署的ollama模型进行判决预测
    
    Args:
        case_text (str): 法律案例文本
    
    Returns:
        str: 判决预测结果
    """
    try:
        # 构造提示词
        prompt = f"你是一个专业的法律助手，请根据以下法律案例预测可能的判决结果：\n\n{case_text}\n\n请给出详细的判决预测："
        
        # 调用ollama模型
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': 'lora-qwen-model:latest',
                'prompt': prompt,
                'stream': False
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('response', '无法生成判决预测')
        else:
            return f"模型调用失败，状态码: {response.status_code}"
    except Exception as e:
        return f"调用模型时发生错误: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)