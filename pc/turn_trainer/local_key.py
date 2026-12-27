"""User-scoped Windows Credential Manager. Never persist keys in app files."""
import ctypes as c
from ctypes import wintypes as w

TARGET='K5-TurnLab/OpenAI-API'
GENERIC=1
LOCAL_MACHINE=2
NOT_FOUND=1168


class Credential(c.Structure):
    _fields_=[('Flags',w.DWORD),('Type',w.DWORD),('TargetName',w.LPWSTR),('Comment',w.LPWSTR),
              ('LastWritten',w.FILETIME),('CredentialBlobSize',w.DWORD),('CredentialBlob',c.c_void_p),
              ('Persist',w.DWORD),('AttributeCount',w.DWORD),('Attributes',c.c_void_p),
              ('TargetAlias',w.LPWSTR),('UserName',w.LPWSTR)]


def _api():
    api=c.WinDLL('advapi32',use_last_error=True)
    api.CredReadW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,c.POINTER(c.POINTER(Credential))]
    api.CredWriteW.argtypes=[c.POINTER(Credential),w.DWORD]
    api.CredDeleteW.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD]
    api.CredFree.argtypes=[c.c_void_p]
    api.CredFree.restype=None
    return api


def read():
    api=_api()
    ptr=c.POINTER(Credential)()
    if not api.CredReadW(TARGET,GENERIC,0,c.byref(ptr)):
        err=c.get_last_error()
        if err==NOT_FOUND:
            return ''
        raise c.WinError(err)
    try:
        cred=ptr.contents
        return c.string_at(cred.CredentialBlob,cred.CredentialBlobSize).decode('utf-16-le')
    finally:
        api.CredFree(ptr)


def store(value):
    value=value.strip()
    if (not value.startswith('sk-') or not 24<=len(value)<=1000 or
        not value.isascii() or not value.isprintable() or any(ch.isspace() for ch in value)):
        raise ValueError('OpenAI에서 발급한 비밀 키 전체를 붙여넣으세요.')
    buf=c.create_unicode_buffer(value)
    item=Credential(Type=GENERIC,TargetName=TARGET,CredentialBlobSize=len(value)*2,
                    CredentialBlob=c.addressof(buf),Persist=LOCAL_MACHINE,UserName='OpenAI')
    try:
        if not _api().CredWriteW(c.byref(item),0):
            raise c.WinError(c.get_last_error())
    finally:
        c.memset(c.addressof(buf),0,c.sizeof(buf))


def forget():
    if not _api().CredDeleteW(TARGET,GENERIC,0):
        err=c.get_last_error()
        if err!=NOT_FOUND:
            raise c.WinError(err)
