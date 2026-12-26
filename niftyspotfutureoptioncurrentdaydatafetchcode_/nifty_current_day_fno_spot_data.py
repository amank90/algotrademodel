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


def get_master_list():
    retry = 0
    while True:
        try:
            contracts_master_list = market_data_login_instance.get_master(exchangeSegmentList=[market_data_login_instance.EXCHANGE_NSEFO])
            contracts_master_list = pd.read_csv(StringIO(contracts_master_list['result']), sep='|', header=None, usecols=range(19), low_memory=False)
            contracts_master_list.columns = ['ExchangeSegment', 'ExchangeInstrumentID', 'InstrumentType', 'Name', 'Description', 'Series', 'NameWithSeries', 'InstrumentID',
                                             'PriceBand.High', 'PriceBand.Low', 'FreezeQty', 'TickSize', 'LotSize', 'Multiplier', 'UnderlyingInstrumentId',
                                             'UnderlyingIndexName', 'ContractExpiration', 'StrikePrice', 'OptionType']
            contracts_master_opt_list = contracts_master_list.copy()
            contracts_master_opt_list = contracts_master_opt_list[
                (contracts_master_opt_list.Name == constants.NIFTY) & (contracts_master_opt_list.Series == constants.SERIES_INDEX_OPTION) & (contracts_master_opt_list.InstrumentType == constants.INSTRUMENT_TYPE_OPTION)]
            contracts_master_opt_list['ContractExpiration'] = pd.to_datetime(contracts_master_opt_list['ContractExpiration']).dt.date
            contracts_master_opt_list['ExchangeInstrumentID'] = contracts_master_opt_list['ExchangeInstrumentID'].astype(int)
            contracts_master_opt_list['LotSize'] = contracts_master_opt_list['LotSize'].astype(int)

            contracts_master_fut_list = contracts_master_list.copy()
            contracts_master_fut_list = contracts_master_fut_list[
                (contracts_master_fut_list.Name == constants.NIFTY) & (contracts_master_fut_list.Series == constants.SERIES_INDEX_FUTURE) & (contracts_master_fut_list.InstrumentType == constants.INSTRUMENT_TYPE_FUTURE)]
            contracts_master_fut_list['ContractExpiration'] = pd.to_datetime(contracts_master_fut_list['ContractExpiration']).dt.date
            contracts_master_fut_list['ExchangeInstrumentID'] = contracts_master_fut_list['ExchangeInstrumentID'].astype(int)
            contracts_master_fut_list['LotSize'] = contracts_master_fut_list['LotSize'].astype(int)

            return contracts_master_opt_list, contracts_master_fut_list
        except Exception as exception:
            print("not able to get master list, retrying....")
            print(exception)
        retry += 1
        if retry == constants.MAXIMUM_RETRY:
            return None


contracts_master_options_list, contracts_master_futures_list = get_master_list()
if contracts_master_options_list is None or contracts_master_futures_list is None:
    print("not able to get master list")
    exit(0)
print("master list fetched successfully....")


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

            list_df = contracts_master_options_list[(contracts_master_options_list.ContractExpiration >= datetime.now(tz=ZoneInfo('Asia/Kolkata')).date())]
            nifty_strikes = []
            banknifty_strikes = []
            finnifty_strikes = []
            for idx, row in list_df.iterrows():
                constants.LOT_MULTIPLIER = row['Multiplier']
                if row['Name'] == constants.NIFTY:
                    constants.NIFTY_LOT_SIZE = row['LotSize']
                    nifty_strikes.append(int(row['StrikePrice']))
                if row['Name'] == constants.BANKNIFTY:
                    constants.BANKNIFTY_LOT_SIZE = row['LotSize']
                    banknifty_strikes.append(int(row['StrikePrice']))
                if row['Name'] == constants.FINNIFTY:
                    constants.FINNIFTY_LOT_SIZE = row['LotSize']
                    finnifty_strikes.append(int(row['StrikePrice']))
            nifty_strikes = list(set(nifty_strikes))
            nifty_strikes.sort()
            banknifty_strikes = list(set(banknifty_strikes))
            banknifty_strikes.sort()
            finnifty_strikes = list(set(finnifty_strikes))
            finnifty_strikes.sort()
            nifty_strike_difference = constants.MAX_POSITIVE_INTEGER
            banknifty_strike_difference = constants.MAX_POSITIVE_INTEGER
            finnifty_strike_difference = constants.MAX_POSITIVE_INTEGER
            for idx in range(0, len(nifty_strikes) - 2):
                nifty_strike_difference = min(nifty_strike_difference, abs(nifty_strikes[idx] - nifty_strikes[idx + 1]))
            for idx in range(0, len(banknifty_strikes) - 2):
                banknifty_strike_difference = min(banknifty_strike_difference, abs(banknifty_strikes[idx] - banknifty_strikes[idx + 1]))
            for idx in range(0, len(finnifty_strikes) - 2):
                finnifty_strike_difference = min(finnifty_strike_difference, abs(finnifty_strikes[idx] - finnifty_strikes[idx + 1]))
            constants.INDEX_STRIKE_DIFFERENCE["NIFTY_STRIKE_DIFFERENCE"] = nifty_strike_difference
            constants.INDEX_STRIKE_DIFFERENCE["BANKNIFTY_STRIKE_DIFFERENCE"] = banknifty_strike_difference
            constants.INDEX_STRIKE_DIFFERENCE["FINNIFTY_STRIKE_DIFFERENCE"] = finnifty_strike_difference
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


def get_options_expiry_dates():
    all_contract_expiration_dates = []
    master_expiry_dates_df = contracts_master_options_list[(contracts_master_options_list.ContractExpiration >= datetime.now(tz=ZoneInfo('Asia/Kolkata')).date())]
    for idx, row in master_expiry_dates_df.iterrows():
        all_contract_expiration_dates.append(row['ContractExpiration'])
    all_contract_expiration_dates = list(set(all_contract_expiration_dates))
    all_contract_expiration_dates.sort()
    return all_contract_expiration_dates


def get_futures_expiry_dates():
    all_contract_expiration_dates = []
    master_expiry_dates_df = contracts_master_futures_list[(contracts_master_futures_list.ContractExpiration >= datetime.now(tz=ZoneInfo('Asia/Kolkata')).date())]
    for idx, row in master_expiry_dates_df.iterrows():
        all_contract_expiration_dates.append(row['ContractExpiration'])
    all_contract_expiration_dates = list(set(all_contract_expiration_dates))
    all_contract_expiration_dates.sort()
    return all_contract_expiration_dates


def get_options_exchange_instrument_id_with_available_strike(symbol_name, low, high):
    strike_difference = constants.INDEX_STRIKE_DIFFERENCE[f"{symbol_name}_STRIKE_DIFFERENCE"]
    low = low - (low * 40) / 100
    high = high + (high * 40) / 100
    lower_strike = round(low / strike_difference) * strike_difference
    higher_strike = round(high / strike_difference) * strike_difference

    expiry_dates = get_options_expiry_dates()
    # only take current and next month expiries
    expiry_dates = expiry_dates[0:min(10, len(expiry_dates))]
    exchange_instrument_id_with_strike_list = []
    exchange_instrument_id_with_strike_list_mp = {}
    for expiry in expiry_dates:
        contracts_list = contracts_master_options_list[(contracts_master_options_list.ContractExpiration == expiry)]
        for idx, row in contracts_list.iterrows():
            strike = int(float(row['StrikePrice']))
            option_type_ce_pe = ""
            if row['OptionType'] == 3:
                option_type_ce_pe = "CE"
            if row['OptionType'] == 4:
                option_type_ce_pe = "PE"
            if option_type_ce_pe == "":
                continue
            key = f"{expiry}#{row['ExchangeInstrumentID']}#{row['StrikePrice']}#{option_type_ce_pe}"
            if lower_strike <= strike <= higher_strike and key not in exchange_instrument_id_with_strike_list_mp:
                exchange_instrument_id_with_strike_list.append(key)
                exchange_instrument_id_with_strike_list_mp[key] = 1
    return exchange_instrument_id_with_strike_list


def get_futures_exchange_instrument_ids():
    exchange_instruments_id = []
    exchange_instruments_id_mp = {}
    expiry_dates = get_futures_expiry_dates()
    print(expiry_dates)
    for expiry in expiry_dates:
        contracts_list = contracts_master_futures_list[(contracts_master_futures_list.ContractExpiration == expiry)]
        for idx, row in contracts_list.iterrows():
            key = f"{expiry}#{row['ExchangeInstrumentID']}"
            if key not in exchange_instruments_id_mp:
                exchange_instruments_id.append(key)
                exchange_instruments_id_mp[key] = 1
    return exchange_instruments_id


while True:
    symbol = constants.NIFTY
    if not is_market_open_today():
        print(today_datetime.date(), "market closed (holiday/weekend) — nothing fetched")
        break
    st_debug = datetime.now(tz=ZoneInfo('Asia/Kolkata'))
    start_time_str = f"{today_datetime.date().strftime('%b')} {today_datetime.date().strftime('%d')} {today_datetime.date().strftime('%Y')} 091500"
    end_time_str = f"{today_datetime.date().strftime('%b')} {today_datetime.date().strftime('%d')} {today_datetime.date().strftime('%Y')} 154000"

    # fetch index spot data
    spot_data_columns = ['Datetime', 'Open', 'High', 'Low', 'Close']
    spot_data = []
    day_low = constants.MAX_POSITIVE_INTEGER
    day_high = constants.MIN_POSITIVE_INTEGER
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
        day_low = min(day_low, low_price)
        day_high = max(day_high, high_price)
    df = pd.DataFrame(spot_data, columns=spot_data_columns)
    spot_out = OUTPUT_ROOT / "nifty_spot_data" / f"{today_datetime.date()}.csv"
    spot_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(spot_out, index=False)

    # fetch index futures data
    future_data_column = ['Datetime', 'ExpiryDate', 'Open', 'High', 'Low', 'Close', 'Volume', 'OpenInterest']
    future_data = []
    futures_exchange_instruments_id = get_futures_exchange_instrument_ids()
    for value in futures_exchange_instruments_id:
        expiry_date = value.split('#')[0]
        exchange_instrument_id = int(value.split('#')[1])
        raw_historical_data_response_index = market_data_login_instance.get_ohlc(constants.EXCHANGE_SEGMENT_NSEFO_NUMBER, exchange_instrument_id, start_time_str, end_time_str, 60)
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
            volume = int(parsed_candle[5])
            open_interest = int(parsed_candle[6])
            future_data.append([formatted_date_time, expiry_date, open_price, high_price, low_price, close_price, volume, open_interest])
    df = pd.DataFrame(future_data, columns=future_data_column)
    future_out = OUTPUT_ROOT / "nifty_future_data" / f"{today_datetime.date()}.csv"
    future_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(future_out, index=False)

    # fetch index option data
    option_data_column = ['Datetime', 'ExpiryDate', 'StrikePrice', 'CE/PE', 'Open', 'High', 'Low', 'Close', 'Volume', 'OpenInterest']
    option_data = []
    options_exchange_instruments_id_with_strike = get_options_exchange_instrument_id_with_available_strike(symbol, day_low, day_high)
    for value in options_exchange_instruments_id_with_strike:
        expiry_date = value.split('#')[0]
        exchange_instrument_id = int(value.split('#')[1])
        strike_price = int(float(value.split('#')[2]))
        option_type = value.split('#')[3]
        raw_historical_data_response_index = market_data_login_instance.get_ohlc(constants.EXCHANGE_SEGMENT_NSEFO_NUMBER, exchange_instrument_id, start_time_str, end_time_str, 60)
        if 'result' not in raw_historical_data_response_index or 'dataReponse' not in raw_historical_data_response_index['result']:
            print(raw_historical_data_response_index)
            continue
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
            volume = int(parsed_candle[5])
            open_interest = int(parsed_candle[6])
            option_data.append([formatted_date_time, expiry_date, strike_price, option_type, open_price, high_price, low_price, close_price, volume, open_interest])
    df = pd.DataFrame(option_data, columns=option_data_column)
    option_out = OUTPUT_ROOT / "nifty_option_data" / f"{today_datetime.date()}.csv"
    option_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(option_out, index=False)
    et_debug = datetime.now(tz=ZoneInfo('Asia/Kolkata'))
    print((et_debug - st_debug).total_seconds() / 60)
    print(today_datetime, "nifty current day spot, fno data cron job complete")
    break
