import os
import time
from datetime import datetime, timezone, timedelta
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import constants
from Connect import XTSConnect

import sys
import redis

source = "WEBAPI"
OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "data" / "algotrading"

if len(sys.argv) < 2:
    print("user account not mentioned to run the strategy, shutting....")
    exit(0)
client_id = sys.argv[1]


def get_redis_instance():
    return redis.Redis(host=constants.REDIS_IP, port=constants.REDIS_PORT, db=0, password=os.environ.get('REDIS_CLIENT_PNL_PASSWORD'))


redis_client = get_redis_instance()


def get_interactive_and_market_api_token():
    client_key = constants.ClientProfileDetailRedisKeyPrefix + client_id
    client_detail = redis_client.hgetall(client_key)
    client_detail = {k.decode('utf-8'): v.decode('utf-8') for k, v in client_detail.items()}

    client_interactive_token = client_detail.get('interactiveApiToken')
    client_market_token = client_detail.get('marketApiToken')

    if not client_interactive_token or not client_market_token:
        raise ValueError(f"Missing token(s) for client_id: {client_id}")

    return client_interactive_token, client_market_token, client_id


client_interactive_api_token, client_market_api_token, client_user_id = get_interactive_and_market_api_token()


def get_interactive_login():
    interactive_login = XTSConnect('API_KEY_INTERACTIVE', 'API_SECRET_INTERACTIVE', source)
    interactive_login.root = constants.XTS_API_BASE_URL
    interactive_login.token = client_interactive_api_token
    interactive_login.userID = client_user_id
    interactive_login.isInvestorClient = True
    return interactive_login


def get_market_data_login():
    market_data_login = XTSConnect('API_KEY_MARKET_DATA', 'API_SECRET_MARKET_DATA', source)
    market_data_login.root = constants.XTS_API_BASE_URL
    market_data_login.token = client_market_api_token
    market_data_login.userID = client_user_id
    market_data_login.isInvestorClient = False
    return market_data_login


interactive_login_instance = get_interactive_login()
market_data_login_instance = get_market_data_login()


def get_exchange_holidays_list():
    retry = 0
    while True:
        try:
            r = requests.get(constants.MARKET_HOLIDAY_ENDPOINT, headers={"Accept": "application/json"})
            holidays = r.json()
            holidays_and_exchange_close = []
            holidays_but_exchange_open = {}
            if len(holidays['data']) > 0:
                for holiday in holidays['data']:
                    if constants.EXCHANGE_NSE in holiday['closed_exchanges']:
                        holidays_and_exchange_close.append(holiday['date'])
                    else:
                        for exchange_timeing in holiday['open_exchanges']:
                            if exchange_timeing['exchange'] == constants.EXCHANGE_NSE:
                                opening_time = datetime.fromtimestamp(float(exchange_timeing['start_time'] / 1000), tz=ZoneInfo('Asia/Kolkata'))
                                closing_time = datetime.fromtimestamp(float(exchange_timeing['end_time'] / 1000), tz=ZoneInfo('Asia/Kolkata'))
                                opening_hour = opening_time.hour
                                opening_minute = opening_time.minute
                                closing_hour = closing_time.hour
                                closing_minute = closing_time.minute
                                holidays_but_exchange_open[holiday['date']] = {'opening_hour': opening_hour, 'opening_minute': opening_minute, 'closing_hour': closing_hour, 'closing_minute': closing_minute}
                constants.HOLIDAYS_AND_EXCHANGE_CLOSED = holidays_and_exchange_close
                constants.HOLIDAYS_BUT_EXCHANGE_OPEN = holidays_but_exchange_open
                return True
            else:
                print("not able to fetch market holidays list, retrying....")
        except Exception as exception:
            print("not able to fetch market holidays list, retrying....")
            print(exception)
        retry += 1
        if retry == constants.MAXIMUM_RETRY:
            return False
        time.sleep(constants.ONE_SECOND_SLEEP)


is_exchange_holidays_list_fetched = get_exchange_holidays_list()
if not is_exchange_holidays_list_fetched:
    print("not able to fetch market holidays list")
    exit(0)
print("fetched market holidays list....")

# Optional 2nd arg: trade date YYYY-MM-DD (default: today IST)
if len(sys.argv) > 2:
    today_datetime = datetime.strptime(sys.argv[2], "%Y-%m-%d").replace(tzinfo=ZoneInfo('Asia/Kolkata'))
else:
    today_datetime = datetime.now(tz=ZoneInfo('Asia/Kolkata'))
print("trade date:", today_datetime.date())


def set_constants():
    retry = 0
    while True:
        try:
            index_list_response = market_data_login_instance.get_index_list(exchangeSegment=constants.EXCHANGE_SEGMENT_NSECM_NUMBER)
            for index_name in index_list_response['result']['indexList']:
                index_name_str = str(index_name)
                if index_name_str.startswith("NIFTY 50_"):
                    constants.INDEX_EXCHANGE_INSTRUMENT_ID["NIFTY_EXCHANGE_INSTRUMENT_ID"] = int(index_name_str.split("_")[1])
                if index_name_str.startswith("NIFTY BANK_"):
                    constants.INDEX_EXCHANGE_INSTRUMENT_ID["BANKNIFTY_EXCHANGE_INSTRUMENT_ID"] = int(index_name_str.split("_")[1])
                if index_name_str.startswith("INDIA VIX_"):
                    constants.INDEX_EXCHANGE_INSTRUMENT_ID["INDIAVIX_EXCHANGE_INSTRUMENT_ID"] = int(index_name_str.split("_")[1])
                if index_name_str.startswith("NIFTY FIN SERVICE_"):
                    constants.INDEX_EXCHANGE_INSTRUMENT_ID["FINNIFTY_EXCHANGE_INSTRUMENT_ID"] = int(index_name_str.split("_")[1])
            return True
        except Exception as exception:
            print("failure in setting up constant, retrying....")
            print(exception)
        retry += 1
        if retry == constants.MAXIMUM_RETRY:
            return False


is_constant_setup_done = set_constants()
if not is_constant_setup_done:
    print("failure in setting up constant")
    exit(0)
print("constants set up done....")


def is_market_open_today():
    current_date = today_datetime.date().strftime('%Y-%m-%d')
    current_weekday = today_datetime.weekday()
    if current_date in constants.HOLIDAYS_AND_EXCHANGE_CLOSED:
        return False

    if current_date in constants.HOLIDAYS_BUT_EXCHANGE_OPEN:
        return True

    is_weekday_allowed = constants.MONDAY_WEEKDAY <= current_weekday <= constants.FRIDAY_WEEKDAY
    return is_weekday_allowed


while True:
    symbol = constants.INDIAVIX
    if not is_market_open_today():
        print(today_datetime.date(), "market closed (holiday/weekend) — nothing fetched")
        break
    st_debug = datetime.now(tz=ZoneInfo('Asia/Kolkata'))
    start_time_str = f"{today_datetime.date().strftime('%b')} {today_datetime.date().strftime('%d')} {today_datetime.date().strftime('%Y')} 091500"
    end_time_str = f"{today_datetime.date().strftime('%b')} {today_datetime.date().strftime('%d')} {today_datetime.date().strftime('%Y')} 154000"

    # fetch index spot data
    spot_data_columns = ['Datetime', 'Open', 'High', 'Low', 'Close']
    spot_data = []
    raw_historical_data_response_index = market_data_login_instance.get_ohlc(constants.EXCHANGE_SEGMENT_NSECM_NUMBER, constants.INDEX_EXCHANGE_INSTRUMENT_ID[f"{symbol}_EXCHANGE_INSTRUMENT_ID"], start_time_str, end_time_str, 60)
    for raw_candle in raw_historical_data_response_index['result']['dataReponse'].split(','):
        parsed_candle = raw_candle.split('|')
        if len(parsed_candle) < 7:
            continue
        date_time = datetime.fromtimestamp(int(parsed_candle[0]), tz=timezone.utc)
        formatted_date_time = date_time.strftime("%Y-%m-%d %H:%M")
        open_price = float(parsed_candle[1])
        high_price = float(parsed_candle[2])
        low_price = float(parsed_candle[3])
        close_price = float(parsed_candle[4])
        spot_data.append([formatted_date_time, open_price, high_price, low_price, close_price])
    df = pd.DataFrame(spot_data, columns=spot_data_columns)
    vix_out = OUTPUT_ROOT / "indiavix_spot_data" / f"{today_datetime.date()}.csv"
    vix_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(vix_out, index=False)

    et_debug = datetime.now(tz=ZoneInfo('Asia/Kolkata'))
    print((et_debug - st_debug).total_seconds() / 60)
    print(today_datetime, "indiavix current day spot data cron job complete")
    break
