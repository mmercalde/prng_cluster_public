# Adds Beta's texts 58 to 69 to the landed messages file. python3 -I make69.py RULING_FILE LANDED_FILE OUT
import hashlib, re, sys
A, M = chr(0x2192), chr(0x2014)
rul = open(sys.argv[1], encoding='utf-8').read().split('\n')
def part(mark):
    i = [n for n, l in enumerate(rul) if l.startswith('=== ') and mark in l]; assert len(i) == 1, (mark, i)
    j = i[0] + 1; out = []
    while j < len(rul) and not re.match('===+( |$)', rul[j]):
        out.append(rul[j]); j += 1
    return '\n'.join(out).strip('\n').split('\n')
def flat(s):
    s = s.replace(A, 'to').replace(M, '-').replace('"', '').replace('*', '')
    return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()[:12]
T = {k: part('(number %d' % k) for k in (58, 59, 60, 61, 62, 63, 65, 66, 67, 68, 69)}
assert T[61][1].startswith("The owner's own words"); T[61] = T[61][:1]
for k in (65, 67):
    T[k][0] = T[k][0].replace('TEAM BETA to TEAM', 'TEAM BETA %s TEAM' % A).replace('R1 - FINAL', 'R1 %s FINAL' % M)
    T[k][-1] = re.sub(r' - Team Beta$', ' %s Team Beta' % M, T[k][-1])
i = [n for n, l in enumerate(T[68]) if l.startswith('I agree with BETA')]; assert i == [1], i
T[68] = T[68][1:]; own = 'I agree with BETA begin the test AND follow these instructions: '
assert T[68][0].startswith(own + '# TEAM BETA'); T[68][0] = T[68][0][len(own):]
J = {k: ('\n' if k > 67 else '\n\n').join(v) for k, v in T.items()}
S = {58: 'e8fd2ab8fded', 59: '64f9ad47ffd8', 60: 'ca310b2f694e', 61: '3afa1d9b1988', 62: '58c99ff44b9b', 63: 'c084d0581f47', 65: '9d47da730a8c', 66: '885840d676ae', 67: 'acfbec0f1614'}
bad = [(k, flat(J[k])) for k in S if flat(J[k]) != S[k]]; print('differ from part 2 or the launcher board:', bad or 'none')
assert not bad
H = {58: 'Correction 2, the stopped comparison, the incident, the scope (2026-12-26, 8:18 PM)',
 59: 'Correction 2, the third fix round and the lost marker (2026-12-26, 8:51 PM)',
 60: 'Correction 2, three approvals recommended (2026-12-26, 9:06 PM)',
 61: "Correction 2 first, the order of work (2026-12-26, 9:28 PM, the part given in the advisor's orders)",
 62: "Correction 2, preliminary review, findings A and B (2026-12-26, 11:34 PM, the sentences given in the advisor's orders)",
 63: 'Correction 2, the evidence reviewed (2026-12-27, 7:28 AM)',
 65: 'Correction 2, X-ALIGN-PLACE R1, final disposition (2026-12-27, 9:32 AM)',
 66: "The small trial of the third run's script (2026-12-27, 9:54 AM)",
 67: 'Row B240 is deferred, five steps to the third practice run (2026-12-27, 10:00 AM)',
 68: 'The third practice run begins, GPU use is looked into (2026-12-27, 10:41 AM)',
 69: 'Completion and controlled practice execution directive (2026-12-27, 11:05 AM)'}
R = '''| 58 | 2026-12-26, 8:18 PM | Correction 2: the stopped comparison may run in limits; the incident; 115 lines to explain | `72128a7` | The eight kinds ran once on the Kamrui (orders of 8:18 and 8:49 PM) |
| 59 | 2026-12-26, 8:51 PM | Correction 2: third fix round; a lost marker must not fall back without a word | `72128a7` | Begun at once; the lost marker after the owner's word of 9:06 PM (orders of 8:53 PM) |
| 60 | 2026-12-26, 9:06 PM | Correction 2: 25 lines for the lost marker, 541 at most; the 137 folders | `72128a7` | The owner over it: "I- owner -concur with beta" (orders of 9:07 PM) |
| 61 | 2026-12-26, 9:28 PM | Correction 2 before everything else | `72128a7` | Orders of 9:28 PM |
| 62 | 2026-12-26, 11:34 PM | Correction 2, preliminary review: findings A (marker) and B (target) | `72128a7` | Both looked at by reading, nothing changed before the owner's word (orders of 11:34 and 11:39 PM) |
| 63 | 2026-12-27, 7:28 AM | Correction 2: A accepted, B to be corrected, six test files | `72128a7` | One last small round (orders of 7:29 AM) |
| 65 | 2026-12-27, 9:32 AM | Correction 2: no material objection to its landing | `72128a7` | The owner's yes, 9:37 AM; landed `9691f25`, 9:56 AM, off |
| 66 | 2026-12-27, 9:54 AM | The small trial of the third run's script on the Kamrui | `72128a7` | Tried and read (orders of 9:54 and 10:29 AM) |
| 67 | 2026-12-27, 10:00 AM | Row B240 deferred; five steps to the third practice run | `9691f25` | Orders of 10:00 AM |
| 68 | 2026-12-27, 10:41 AM | Begin the third practice run; look into the use of the GPUs, reading only | `9691f25` | The owner over it: "I agree with BETA begin the test AND follow these instructions:"; the run began 10:42 AM |
| 69 | 2026-12-27, 11:05 AM | Completion and controlled practice execution directive | `9691f25` | Given with the owner's own directive of the same minute, which stands in the ruling file; all four sessions renewed (orders of 11:08 AM) |'''
N = "2026-12-27, on the numbers: they are those of the owner's ruling file, and it has no text 64. The finisher's board had called the text of 2026-12-27, 9:32 AM number 64; it is number 65. The landed files of correction 2 name no number, so nothing in them is wrong."
s = open(sys.argv[2], encoding='utf-8').read()
r = [l for l in s.split('\n') if l.startswith('| 57 |')]; assert len(r) == 1 and '## 58.' not in s
old = s; s = s.replace(r[0], r[0] + '\n' + R + '\n\n' + N)
s = s.rstrip('\n') + '\n' + ''.join('\n---\n\n## %d. %s\n\n%s\n' % (k, H[k], J[k]) for k in T)
assert s.startswith(old[:old.index(r[0])]) and old[old.index(r[0]) + len(r[0]):].rstrip('\n') in s
open(sys.argv[3], 'x', encoding='utf-8').write(s); print(len(s.encode()), hashlib.sha256(s.encode()).hexdigest())
