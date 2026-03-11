import json
import sys


def convert_item(item):
    messages = item.get("messages", [])

    user_content = ""
    assistant_content = ""

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user" and not user_content:
            user_content = content
        elif role == "assistant" and not assistant_content:
            assistant_content = content

    return {
        "instruction": user_content,
        "input": "",
        "output": assistant_content
    }


def main(input_path, output_path):
    converted = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                converted.append(convert_item(item))
            except json.JSONDecodeError as e:
                print(f"第 {line_num} 行 JSON 解析失败: {e}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"转换完成，共 {len(converted)} 条，已保存到: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python convert_jsonl_to_alpaca.py input.jsonl output.json")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    main(input_path, output_path)