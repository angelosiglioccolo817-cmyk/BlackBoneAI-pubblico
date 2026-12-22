with open(r'E:\BlackBoneAI\frontend\index.html', 'r', encoding='utf-8') as f:
    content = f.read()

# Find asstWire function
start = content.find('function asstWire() {')
if start == -1:
    print('asstWire not found')
else:
    brace_count = 0
    in_string = False
    string_char = ''
    for i, ch in enumerate(content[start:]):
        if ch in ('"', "'") and (i == 0 or content[start+i-1] != '\\'):
            if not in_string:
                in_string = True
                string_char = ch
            elif ch == string_char:
                in_string = False
        elif not in_string:
            if ch == '{':
                brace_count += 1
            elif ch == '}':
                brace_count -= 1
                if brace_count == 0:
                    print(f'Function closes at offset {i}')
                    print(f'Context: ...{content[start+i-50:start+i+50]}...')
                    break
    else:
        print(f'Unbalanced braces, final count: {brace_count}')