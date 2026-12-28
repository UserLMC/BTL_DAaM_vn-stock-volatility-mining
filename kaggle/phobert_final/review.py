"""Train-only evidence review. Stable ID prefixes are pinned to the verified input archive."""
import re
from collections import Counter

# (aspect index, sentiment, 1-based supporting passages, rationale)
DECISIONS={
'41714e1f67c0b2':(5,'2',[2],'Xuất khẩu thép gấp 2,34 lần và lần đầu xuất siêu, kết quả ngành đã xảy ra.'),
'6a8c6a137b4bd8':(5,'1',[2],'Biên lợi nhuận kỳ vọng tốt hơn, triển vọng xuất khẩu chưa phải kết quả thực hiện.'),
'7f85afedbec609':(5,'1',[10],'Đầu tư công được kỳ vọng hỗ trợ ngành vật liệu xây dựng.'),
'42a326536abf66':(3,'0',[1],'KSB miễn nhiệm thành viên HĐQT. Không suy diễn tác động tích cực từ trích đoạn PDF lỗi ký tự.'),
'aedd2e17b6e3bc':(3,'2',[2,11],'Vụ kiện của công ty con MSN đã có phán quyết 130 triệu USD và bài nêu tác động hơn 1.200 tỷ đồng lên lợi nhuận. Tin hồi cứu, chỉ dùng cho NLP.'),
'ff2e444d7e0c04':(3,'2',[1,2],'Quyết định chính thức đưa DXG ra khỏi diện cảnh báo từ 06/08/2021, kết thúc trạng thái cảnh báo chính thức.'),
'4b08600ca81767':(3,None,[2],'Thông báo cùng quyết định đưa DXG khỏi diện cảnh báo.'),
'7fc53263e12a00':(4,'2',[2,5,8,7],'HAX 2020. Nghị định giảm 50% lệ phí đã áp dụng, cả bốn đại lý vượt chỉ tiêu, lợi nhuận cả năm gấp 2,5 lần. Có thêm tác động từ lãi vay.'),
'885932c27f9ddd':(4,None,[2,11,12,10],'Cùng sự kiện HAX 2020 và trùng đoạn. Bỏ ô này để tránh đếm hai lần.'),
'86375c8207a3af':(4,'1',[6,10,12],'HAX quý I/2022. Nghị định 103 còn hiệu lực hỗ trợ sức mua. Không suy diễn lợi nhuận vượt trội.'),
'bc160c151602f0':(4,'-1',[12],'DIG chịu áp lực tâm lý khi room tín dụng bị siết và lãi suất tăng.'),
'56f70b9458d4ba':(4,None,[1,2],'HSC là nguồn nhận định chung về lãi suất, chưa xác định tác động trực tiếp lên HCM.'),
'bb05ba5bb7afd0':(4,'1',[1,2,10],'Đề xuất giảm thuế tạo kỳ vọng ngắn hạn cho nhóm bán lẻ có MWG.'),
'6e6923b1976486':(4,'1',[7],'MB xác nhận được giao hạn mức sớm, không thiếu room tín dụng.'),
'8f9f2ad45542e1':(4,'1',[11],'Chính sách hỗ trợ thị trường khi Vinhomes ra sản phẩm.'),
'3730e9bdf79e30':(4,'1',[5,7],'MWG hồi phục trong bối cảnh chính sách hỗ trợ có hiệu lực.'),
'c73c4d0aa32407':(2,'-2',[1,2,9,13],'DIG dừng hẳn đợt chào bán 100 triệu cổ phiếu sau nhiều lần lùi và giảm giá. Kế hoạch vốn cho dự án 1.500 tỷ bị gián đoạn.'),
'd6859b62094db1':(2,None,[1],'Cùng sự kiện DIG hủy phát hành, giữ bản có số liệu và lý do.'),
'fed0cf6f99e08f':(2,'-2',[2],'DXG hủy phát hành 200 triệu cổ phiếu giữa lúc thiếu vốn.'),
'e90aa44683ef5a':(2,None,[1],'Thông báo cùng đợt DXG dừng phát hành.'),
'65aae2ccfb3d2c':(2,'-2',[1,2,3,6],'HAX hủy phương án huy động vốn quy mô 86% số cổ phần, chuyển sang vay ngân hàng.'),
'33edf1a21c35a3':(2,'2',[2,13,7],'VPBank hoàn tất phát hành chiến lược 15% cho SMBC. Quy mô vốn chủ được ước tính tăng từ 103,5 lên xấp xỉ 140 nghìn tỷ.'),
'7beac66a5cc2b5':(2,'1',[2,5],'SSI chào bán thành công gần 497 triệu cổ phiếu và củng cố nguồn lực.'),
'10fcf87f295880':(2,'1',[1,2],'NLG đã thu ròng 1.996,5 tỷ từ đợt phát hành.'),
'f87e04da642d2a':(2,'1',[7],'DIG hoàn tất huy động 1.500 tỷ cho dự án Bắc Vũng Tàu.'),
'22412170c7f179':(2,'1',[1,2],'CTG được chấp thuận tăng vốn, mở đường chia cổ tức.'),
'619458f025d746':(2,'0',[1],'VCI chia cổ phiếu thưởng, chưa có căn cứ tăng giá trị cho cổ đông.'),
'16adb95417b4bc':(2,'-1',[1],'DGW hủy kế hoạch ESOP.'),
'6ef33596f98d3d':(2,'-1',[1],'CTR lùi thời điểm chi trả cổ tức.'),
'1bf5cfce4845ba':(2,'-1',[1],'HPG dự kiến không chia cổ tức.'),
'c3b2be5407baa9':(2,'-1',[1],'Thị trường không thuận lợi, HAX rút hồ sơ chào bán.'),
'b2bec5e149f90d':(2,'-1',[1],'HT1 hủy ngày chốt quyền, chưa kết luận hủy cổ tức.'),
}
def rx(s):return re.compile(s,re.I).search
# A routine shareholder operation has no intrinsic direction. A vote count in a
# meeting transcript or an insider transaction alone does not prove issuance.
action=rx(r'cổ tức|cổ phiếu thưởng|\besop\b|(?:cp|cổ phiếu) quỹ|quyền mua (?:cp|cổ)|(?:phát hành|chào bán|mua lại|chia tách|phân phối|hoán đổi).{0,52}?(?:cổ phiếu|cổ phần|\bcp\b|trái phiếu)|(?:cổ phiếu|cổ phần|trái phiếu).{0,18}phát hành|chia (?:tách|thưởng) cổ phiếu|tăng vốn điều lệ|chốt quyền|quyền nhận cổ phiếu')
rights=rx(r'GDKHQ|ngày giao dịch không hưởng quyền|ngày (?:đăng ký cuối cùng|ĐKCC).{0,90}(?:cổ đông|quyền|đại hội|ĐHCĐ|ĐHĐCĐ)|chốt (?:danh sách|quyền).{0,48}cổ đông|(?:thực hiện quyền|quyền tham dự).{0,24}(?:đại hội|ĐHĐCĐ|ĐHCĐ)|số lượng (?:cp|cổ phiếu) có quyền biểu quyết')
risk=rx(r'hủy|huỷ|đình chỉ|tạm (?:dừng|hoãn)|thất bại|không (?:thành công|thực hiện|chia|trả|phân phối|phát hành|chào bán)|chưa phân phối|bất thành|rút hồ sơ|dừng (?:triển khai|hồ sơ)|gia hạn|giải chấp|không đủ|chậm (?:trả|thanh toán)|trì hoãn|lùi (?:ngày|thời gian)|pha loãng|kỷ lục|cao nhất|hưởng lợi|vỡ nợ')
routine=rx(r'nghị quyết|đăng ký|báo cáo|thông báo|quyết định|ngày |chốt |phương án|thực hiện|thông qua|phê duyệt|trả cổ tức|chi trả|tạm ứng|phát hành|chào bán|chia cổ tức|quyền mua|giao dịch|mua lại|cổ phiếu thưởng|ESOP|GDKHQ|số lượng|kết quả|phân phối|đã mua')
insider=rx(r'người (?:nội bộ|có liên quan)|giao dịch (?:cp|cổ phiếu)|đăng ký (?:mua|bán)|đã (?:mua|bán)|cổ đông lớn|thay đổi (?:tỷ lệ|sở hữu)')
ambiguous=rx(r'quyền mua|thưởng cổ|cổ phiếu mới|cổ phiếu phát|mua lại|chia tách|cổ tức|cỗ tức|cô tức|cồ tức|dividend|buyback|stock split|bonus shares|share issuance|phát hành thêm|chào bán|tăng vốn|GDKHQ|thực hiện quyền|quyền nhận|phát hành riêng lẻ')
def classify(r,row,e):
    title=r['title'].strip()
    seg=row['selected']
    full=len(seg)==row['parts'] and not r['warnings']
    header=title.partition(':')[0]
    formal=header==r['ticker'] and ':' in title
    label=e['label']
    if formal and not risk(title):
        if rights(title) or (action(title) and routine(title)):
            return ('0',[1],'issuer_notice')
        for j,p in enumerate(seg[1:],2):
            q=p['quote']
            if p['source'] in ('body','lead') and p['start']==0 and action(q) and routine(q) and not risk(q) and len(q)<320:
                return ('0',[j],'issuer_text')
    if full and formal and insider(title) and not any(action(p['quote']) or rights(p['quote']) or ambiguous(p['quote']) for p in seg):
        return ('Absent',[],'secondary_trade')
    if label=='Absent':
        if any(action(p['quote']) or rights(p['quote']) for p in seg):
            return (None,[],'possible_missed_event')
        return ('pass',[],'no_action_reported')
    if label=='Uncertain':return ('pass',[],'unresolved')
    # Unverified directional predictions are withheld, including ungrounded
    # "very positive" routine issuances and investor trades.
    return (None,[],'direction_or_topic_unverified')

DECISIONS.update({
'a7ca52b415bede':(4,'-1',[6],'MWG nêu lãi suất tăng làm tăng chi phí tài chính.'),
'5b441e719cd899':(4,'-1',[8,9],'FRT nêu lạm phát, lãi suất cao và sức mua suy yếu cùng yếu tố cạnh tranh.'),
'63e93cf2fefb98':(4,'-2',[4,7,2],'HPG nêu cú sốc vĩ mô chưa từng có và lần đầu lỗ sâu hai quý.'),
'fae7cdd6b96518':(4,None,[14],'Không có căn cứ về vĩ mô ở đoạn được chọn.'),
'9061f187b9e634':(4,'-1',[11,7],'HPG nêu áp lực tín dụng, tỷ giá và lãi suất cùng nhiều nguyên nhân khác.'),
'61d9db1174a98a':(4,None,[2,5,10],'Số lỗ và triển vọng ngành không chứng minh tác động đặc biệt tiêu cực của chính sách lên HAX.'),
'99e14f18fa14f7':(2,'1',[1],'DIG huy động thành công vốn cho Long Tân.'),
'63bb82baf669c5':(2,'1',[1,2],'STB phát hành thành công và bổ sung nguồn vốn cho vay.'),
'635d61cabb1816':(2,'1',[1,2],'CTG phê duyệt trả cổ tức sớm hơn dự kiến.'),
'323b335203562a':(2,'1',[1,2],'STB lần đầu có kế hoạch chia sau sáp nhập, vẫn chờ phê duyệt.'),
'0177d408ecb9e6':(2,'-1',[1,2],'DXG đề nghị dừng phát hành sau hai năm trì hoãn.'),
'd2871bf20721cb':(2,'-1',[1],'HSG muốn lùi mua cổ phiếu quỹ, đảo chiều kế hoạch.'),
'975b96881488fc':(2,'-1',[2],'SHS còn 6 triệu cổ phiếu chưa phân phối trong đợt chào bán.'),
'52d0ea69d6b604':(2,'0',[1,2],'HAX chuyển đổi trái phiếu theo điều khoản đã công bố.'),
'65c884d0df76d4':(2,'0',[1],'HSG hoàn tất ESOP, chưa đủ căn cứ kết luận có lợi hay bất lợi.'),
})
for prefix in ('08b197cab4e8d3','c06683b14ff29a','9c1091d28d1821','34659ec44ffec4','6d4a2f87b4fd9f','59d0da30dd4666','6f753c7a429715','740aa70a886202'):
    DECISIONS[prefix]=(2,'-1',[1],'Nghị quyết xử lý lượng cổ phần chưa phân phối hết, tín hiệu hạn chế ở đợt phân phối, không kết luận thất bại toàn bộ.')
REASONS={
'issuer_notice':'Thông báo thủ tục của tổ chức phát hành hoặc quyền cổ đông, không suy diễn lợi ích.',
'issuer_text':'Nội dung thông báo nêu hoạt động vốn hoặc quyền, không suy diễn lợi ích.',
'secondary_trade':'Giao dịch thứ cấp trong tài liệu đủ đoạn, không tìm thấy sự kiện vốn hoặc quyền.',
'possible_missed_event':'Có dấu hiệu sự kiện bị bỏ sót, loại ô khỏi Train.',
'direction_or_topic_unverified':'Chưa đủ căn cứ xác nhận đúng chủ thể, chủ đề hoặc mức cảm xúc, loại ô khỏi Train.',
'unresolved':'Không có đoạn dẫn hoặc mô hình từ chối, không dùng để train.',
'no_action_reported':'Giữ kiểm tra Absent gốc, loại nếu thiếu đoạn.',
}
class Review:
    def __init__(self):
        self.seen=Counter()
        self.rows=[]
        self.raw=[]
    def __call__(self,r,row,checked):
        if r['split']!='train':return checked
        prefix=r['id'][:14]
        conflict=bool(re.match(r'^[A-Z]{3}:',r['title']) and not r['title'].startswith(r['ticker']+':'))
        for j,e in enumerate(checked):
            self.raw.append({k:e[k] for k in ('id','aspect','label','kept')})
            if j!=2 and (prefix not in DECISIONS or DECISIONS[prefix][0]!=j):
                if conflict:
                    e['kept']=False
                    e['flags']+='|check_target'
                continue
            code,ptr,score,conf=row['answers'][j]
            record=dict(id=r['id'],ticker=r['ticker'],title=r['title'],aspect=e['aspect'],
                        teacher_label=e['label'],teacher_kept=e['kept'],teacher_flags=e['flags'],
                        teacher_code=int(code),teacher_pointer=int(ptr),teacher_score=score,teacher_pointer_score=conf)
            if prefix in DECISIONS and DECISIONS[prefix][0]==j:
                _,value,refs,reason=DECISIONS[prefix]
                self.seen[prefix]+=1
                method='case_review'
            else:
                value,refs,method=classify(r,row,e)
                reason=REASONS[method]
            if value is None:
                # Preserve the teacher's candidate in the audit. It is masked, not a new neutral label.
                e['kept']=False
                e['flags']+='|withheld'
            elif value!='pass':
                assert (value=='Absent')==(not refs)
                flags=set(r['warnings'])
                for n in refs:
                    p=row['selected'][n-1]
                    assert 1<=n<=len(row['selected']) and len(p['quote'].strip())>=12
                    if p['source'] in ('pdf','ocr'):assert p['page'] and p['pdf_sha256']
                    if p['source']=='ocr':assert p['ocr_confidence']>=85
                if value=='Absent':assert len(row['selected'])==row['parts'] and not flags
                if value in ('2','-2'):flags.add('extreme')
                # Remove old quote metadata before linking the new evidence.
                if ptr:
                    for key in row['selected'][int(ptr)-1]:e.pop(key,None)
                if refs:e.update(row['selected'][refs[0]-1])
                e.update(label=value,kept=not flags-{'extreme','partial_pdf'},pointer=refs[0] if refs else 0,
                         score=None,evidence_score=None,flags='|'.join(sorted(flags)))
            if conflict:
                e['kept']=False
                e['flags']+='|check_target'
            e.update(review_method=method,review_reason=reason,support_pointers=','.join(map(str,refs)))
            self.rows.append(dict(**record,method=method,reason=reason,label=e['label'],kept=e['kept'],
                                  pointer=e['pointer'],support_pointers=e['support_pointers'],quote=e.get('quote','')))
        return checked
