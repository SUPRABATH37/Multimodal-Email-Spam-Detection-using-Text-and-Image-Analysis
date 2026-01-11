import pandas as pd
import re
from email import message_from_string
from email.utils import parsedate_tz, mktime_tz
from datetime import datetime
from collections import Counter


df = pd.read_csv(r"C:\Users\bodav\Downloads\spam_assassin.csv\spam_assassin.csv")


def extract_sender_domain(header):
    match = re.search(r'From:\s.*<(.+?)>', header)
    if match:
        return match.group(1).split('@')[-1]
    match = re.search(r'From\s+(\S+@\S+)', header)
    return match.group(1).split('@')[-1] if match else None

def extract_return_path(header):
    match = re.search(r'Return-Path:\s*<?(\S+?)>?[\s\n]', header)
    return match.group(1).split('@')[-1] if match else None

def extract_hop_count(header):
    return header.count("Received:")

def extract_unverified_ip(header):
    return int("unverified" in header.lower())

def extract_ip_addresses(header):
    return re.findall(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b', header)

def extract_message_id_domain(header):
    match = re.search(r'Message-Id:\s*<.*@(.+?)>', header)
    return match.group(1) if match else None

def extract_mime_charset(header):
    match = re.search(r'Content-Type:.*charset="?([\w\-]+)"?', header)
    return match.group(1).lower() if match else "unknown"

def extract_weekday_and_hour(header):
    match = re.search(r'Date:\s*(.+)', header)
    if match:
        try:
            parsed = parsedate_tz(match.group(1))
            if parsed:
                timestamp = mktime_tz(parsed)
                if timestamp > 0:
                    dt = datetime.fromtimestamp(timestamp)
                    return dt.strftime("%A"), dt.hour
        except Exception:
            pass
    return "Unknown", -1


def extract_features(header):
    sender_domain = extract_sender_domain(header)
    return_path = extract_return_path(header)
    hop_count = extract_hop_count(header)
    unverified_ip = extract_unverified_ip(header)
    ip_list = extract_ip_addresses(header)
    ip_count = len(ip_list)
    message_id_domain = extract_message_id_domain(header)
    mime_charset = extract_mime_charset(header)
    weekday, hour = extract_weekday_and_hour(header)

    return {
        "sender_domain": sender_domain,
        "return_path_domain": return_path,
        "hop_count": hop_count,
        "unverified_ip": unverified_ip,
        "ip_count": ip_count,
        "message_id_domain": message_id_domain,
        "mime_charset": mime_charset,
        "weekday": weekday,
        "hour": hour
    }

features_df = df["text"].apply(extract_features).apply(pd.Series)
final_df = pd.concat([features_df, df["target"]], axis=1)

for col in ["sender_domain", "return_path_domain", "message_id_domain", "mime_charset", "weekday"]:
    final_df[col] = final_df[col].astype("category").cat.codes


final_df.to_csv("processed_header_features.csv", index=False)
