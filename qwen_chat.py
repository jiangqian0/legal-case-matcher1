import os
import json
from dashscope import Generation
from legal_case_matcher import LegalCaseMatcher

def call_qwen_model(prompt):
    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': prompt}
    ]
    response = Generation.call(
        # 若没有配置环境变量，请用阿里云百炼API Key将下行替换为：api_key = "sk-xxx",
        api_key="sk-4144887c21f8437999f2c4b57764c8d4",
        model="qwen-turbo",
        messages=messages,
        result_format="message"
    )
    if response.status_code == 200:
        return response.output.choices[0].message.content
    else:
        error_msg = f"HTTP返回码：{response.status_code}\n"
        error_msg += f"错误码：{response.code}\n"
        error_msg += f"错误信息：{response.message}\n"
        error_msg += "请参考文档：https://help.aliyun.com/zh/model-studio/developer-reference/error-code"
        return error_msg


def extract_legal_elements(case_text):
    """从法律案例中提取核心法律要素
    
    Args:
        case_text (str): 法律案例文本
    
    Returns:
        dict: 包含提取的法律要素的字典
    """
    # 读取提示词模板
    with open('legal_prompt_template.txt', 'r', encoding='utf-8') as f:
        prompt_template = f.read()
    
    # 构造完整的消息
    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': f"{prompt_template}\n\n请分析以下法律案例:\n{case_text}"}
    ]
    
    # 调用大模型
    response = Generation.call(
        api_key="sk-4144887c21f8437999f2c4b57764c8d4",
        model="qwen-turbo",
        messages=messages,
        result_format="message"
    )
    
    if response.status_code == 200:
        try:
            # 获取模型响应内容
            content = response.output.choices[0].message.content
            
            # 清理内容中的控制字符
            import re
            # 移除控制字符（除了换行符、制表符等常见字符）
            cleaned_content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', content)
            
            # 尝试解析清理后的JSON
            result = json.loads(cleaned_content)
            return result
        except json.JSONDecodeError as e:
            # JSON解析失败，尝试修复常见的JSON格式问题
            try:
                # 尝试查找JSON对象的开始和结束位置
                start_idx = cleaned_content.find('{')
                end_idx = cleaned_content.rfind('}')
                if start_idx != -1 and end_idx != -1:
                    json_str = cleaned_content[start_idx:end_idx+1]
                    result = json.loads(json_str)
                    return result
                else:
                    # 如果找不到JSON对象，返回错误信息
                    return {"error": f"无法解析JSON格式: {str(e)}", "raw_response": cleaned_content[:200]}
            except:
                return {"error": f"JSON解析失败: {str(e)}", "raw_response": cleaned_content[:200]}
        except Exception as e:
            # 捕获其他可能的异常
            return {"error": f"处理响应时发生错误: {str(e)}", "raw_response": str(response)}
    else:
        return {
            "error": f"API调用失败",
            "status_code": response.status_code,
            "error_code": response.code,
            "error_message": response.message
        }


def main():
    # 步骤1: 法律案例要素提取
    print("=== 法律案例要素提取与匹配 ===")
    case_text = input("请输入法律案例文本: ")
    result = extract_legal_elements(case_text)
    print("提取的法律要素:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # 步骤2: 法律案例匹配
    print("\n=== 法律案例匹配 ===")
    # 创建匹配器实例
    matcher = LegalCaseMatcher('merged_cases.json')
    
    # 使用步骤2中提取的要素进行匹配
    # 将提取的要素转换为文本格式用于匹配
    query_parts = []
    for key, value in result.items():
        if value and key != "error":  # 只添加非空且非错误的要素
            query_parts.append(f"{key}: {value}")
    query_text = "\n".join(query_parts)
    
    # 如果没有提取到任何要素，使用原始案例文本
    if not query_text.strip():
        query_text = case_text
    
    # 查找最相似的案例
    print("\n正在查找最相似的案例...")
    top_cases = matcher.find_top_k_similar_cases(query_text, k=5)
    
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
            # 清理法人信息，只显示前两行，避免过长文本
            legal_entity_info = input_data['法人']
            legal_entity_lines = legal_entity_info.split('\n')[:2]
            # 进一步清理每行文本，移除多余的引号和编号
            cleaned_lines = []
            for line in legal_entity_lines:
                # 移除行首的编号和引号
                cleaned_line = line.strip()
                if cleaned_line.startswith('[1]') or cleaned_line.startswith('[2]'):
                    cleaned_line = cleaned_line[3:].strip()
                if cleaned_line.startswith('"') and cleaned_line.endswith('"'):
                    cleaned_line = cleaned_line[1:-1]
                cleaned_lines.append(cleaned_line)
            print(f"  法人: {' '.join(cleaned_lines)}")
        if '客体' in input_data:
            # 清理客体信息，只显示前几行，避免过长文本
            object_info = input_data['客体']
            object_lines = object_info.split('\n')[:3]
            # 进一步清理每行文本，移除多余的引号和编号
            cleaned_lines = []
            for line in object_lines:
                # 移除行首的编号和引号
                cleaned_line = line.strip()
                if cleaned_line.startswith('[1]') or cleaned_line.startswith('[2]') or cleaned_line.startswith('[3]'):
                    cleaned_line = cleaned_line[3:].strip()
                if cleaned_line.startswith('"') and cleaned_line.endswith('"'):
                    cleaned_line = cleaned_line[1:-1]
                cleaned_lines.append(cleaned_line)
            # 如果清理后的行太多，只取前几行
            if len(cleaned_lines) > 2:
                cleaned_lines = cleaned_lines[:2]
            print(f"  客体: {' '.join(cleaned_lines)}")


if __name__ == '__main__':
    # 请确保已设置环境变量DASHSCOPE_API_KEY，或者直接在代码中设置api_key
    # Windows设置环境变量命令: set DASHSCOPE_API_KEY=your_api_key_here
    # Linux/Mac设置环境变量命令: export DASHSCOPE_API_KEY=your_api_key_here
    
    main()
    
    # 测试用例（可选）
    # test_case = "原告张三诉称，其于2023年1月1日在北京市朝阳区某商场购买了被告北京某某科技有限公司生产的智能手表，该手表存在质量问题，导致其手腕过敏。张三要求被告退货并赔偿医疗费用1000元。"
    # print("测试案例:")
    # print(test_case)
    # result = extract_legal_elements(test_case)
    # print("提取的法律要素:")
    # print(json.dumps(result, ensure_ascii=False, indent=2))