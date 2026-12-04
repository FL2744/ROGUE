class ByteTokenizer:
    eos_token_id=0
    def encode(self,text,**kwargs):return list(text.encode('utf-8'))
    def decode(self,ids,**kwargs):return bytes(ids).decode('utf-8',errors='replace')

def load_tokenizer(c):
    if c.tokenizer=='byte':return ByteTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(c.tokenizer,revision=c.tokenizer_revision)
