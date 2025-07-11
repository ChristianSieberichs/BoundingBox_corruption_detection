import os
import logging
import traceback

from datetime import date, datetime
from functools import wraps

filelogger = logging.getLogger()
filelogger.setLevel(logging.INFO)

def start_logging(caller):
    """initilization of a logger to log progress, errors and warnings into a log-file"""
    log_without_format(f'\n\n========================================================')
    log_without_format(f'Logging of {caller}')
    log_without_format(f'started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    log_without_format('========================================================')

    _change_handler()

def log_without_format(log_str:str):
    _change_handler(info=False)
    filelogger.info(log_str)
    _change_handler()

def _change_handler(info:bool=True):
    _remove_handler(filelogger)

    fh = logging.FileHandler(filename=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'log/log_'+date.today().strftime("%Y-%m-%d")+'.log'), mode='a')
    if info:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s: %(message)s')
    else:
        formatter = logging.Formatter('%(message)s')
    fh.setFormatter(formatter)
    filelogger.addHandler(fh)

def _remove_handler(logger:logging.Logger):
    for handler in logger.handlers:
        logger.removeHandler(handler)

def log_settings(setting):
    logging.info('Parameters:')
    for key, value in setting.items():
        log_without_format(key+': ' + str(value))
    """log_without_format('feature_extractor:   ' + setting['feature_extractor'])
    log_without_format('metric:              ' + setting['metric'])
    log_without_format('max_neighbors:       ' + str(setting['max_neighbors']))
    log_without_format('knn:                 ' + str(setting['knn']))
    log_without_format('loadifpossible:      ' + str(setting['loadifpossible']))
    log_without_format('add_noise:           ' + str(setting['add_noise']))
    log_without_format('noise_type:          ' + setting['noise_type'])
    log_without_format('noise_rate:          ' + str(setting['noise_rate']))
    log_without_format('min_similarity:      ' + str(setting['min_similarity']))
    log_without_format('device:              ' + setting['device']+'\n')"""

def exception_handler(logging_str=None, error_reasons_txt=None, error_reasons_var=None):
    """exception handler used as a decorator.
    
    Decorates a method and wraps its execution into a try-except-statement with traceback logging.

    Args:
        logging_str (str, optional): String to be logged as a standard. Defaults to None.
        error_reasons_txt (_type_, optional): String to be logged for error reasons. Defaults to None.
        error_reasons_var (_type_, optional): String to be logged for error reasons. Defaults to None.
    """
    def decorator(func):
        @wraps(func)
        def inner(self, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except KeyboardInterrupt:
                print('Exiting due to KeyboardInterrupt')
                logging.warning('Exiting due to KeyboardInterrupt')
                exit()
            except Exception as e:
                if logging_str is not None:
                    logging.error(logging_str)
                else:
                    logging.error('Unexpected error with traceback:\n' + traceback.extract_tb(e), exc_info=e)
                logging.error('Traceback:\n', exc_info=e)
                reason_str = []
                if error_reasons_txt is not None:
                    for reason in error_reasons_txt:
                        reason_str.append(reason)
                if error_reasons_var is not None:
                    for reason in error_reasons_var:
                        reason_str.append(reason[0] + ': ' + str(getattr(self, reason[1])))
                        #logging.info(reason + ': ' + getattr(self, reason))
                if reason_str != []:
                    logging.info('possible reasons are: ' + '\n'.join(reason_str))
                    logging.info('for detailed description look at the Traceback')
                
        return inner
    return decorator